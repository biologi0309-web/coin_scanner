import time
from datetime import datetime, timezone, timedelta
import requests
import numpy as np
import pandas as pd

# ==========================================
# 1. 사용자 설정 영역 (급등주 포착률 상향 조정)
# ==========================================
NTFY_TOPIC = "coin-alert-j0069006"
MIN_TRADE_VALUE_24H = 2_000_000_000      # 최소 24시간 거래대금 (20억 원 이상)
GC_LOOKBACK = 6                          # 최근 6봉(150분) 이내 골든크로스 허용
USE_DAILY_TREND_FILTER = False           # 일봉 20일선 아래 반등 급등주도 허용
RSI_MIN, RSI_MAX = 35, 78                # 상승 탄력 구간 허용 범위 확대
VOL_SPIKE_MULTIPLIER = 2.5               # 추세 돌파 시 거래량 급증 기준 (평균 대비 2.5배)

HEADERS = {"User-Agent": "Mozilla/5.0"}


# ==========================================
# 2. 알림 발송 모듈 (ntfy)
# ==========================================
def send_ntfy(title: str, message: str, priority: str = "high", tags: str = "chart_with_upwards_trend"):
    url = f"https://ntfy.sh/{NTFY_TOPIC}"
    try:
        requests.post(
            url,
            data=message.encode("utf-8"),
            headers={
                "Title": title.encode("utf-8"),
                "Priority": priority,
                "Tags": tags,
            },
            timeout=10,
        )
    except Exception as e:
        print(f"[ntfy 전송 오류] {e}")


# ==========================================
# 3. 기술적 지표 및 하이킨아시 계산 모듈
# ==========================================
def resample_to_25m(df_5m: pd.DataFrame) -> pd.DataFrame:
    """5분봉 데이터를 25분봉으로 리샘플링합니다."""
    return (
        df_5m.resample("25min")
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        .dropna()
    )


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """EMA 5/25, RSI 14, 거래량 평균, 하이킨아시 지표를 계산합니다."""
    data = df.copy()

    # EMA 5 & 25
    data["ema5"] = data["close"].ewm(span=5, adjust=False).mean()
    data["ema25"] = data["close"].ewm(span=25, adjust=False).mean()
    data["gc_cross"] = (data["ema5"].shift(1) <= data["ema25"].shift(1)) & (
        data["ema5"] > data["ema25"]
    )

    # RSI 14
    delta = data["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["rsi"] = 100 - (100 / (1 + rs))

    # 직전 20봉 평균 거래량
    data["vol_ma20"] = data["volume"].rolling(window=20).mean()

    # 하이킨아시 (Heikin-Ashi)
    data["ha_close"] = (data["open"] + data["high"] + data["low"] + data["close"]) / 4
    ha_open = [(data["open"].iloc[0] + data["close"].iloc[0]) / 2]
    for i in range(1, len(data)):
        ha_open.append((ha_open[i - 1] + data["ha_close"].iloc[i - 1]) / 2)
    data["ha_open"] = ha_open
    data["ha_bullish"] = data["ha_close"] > data["ha_open"]

    return data


def evaluate_signal(df_25m: pd.DataFrame, is_daily_uptrend: bool) -> dict | None:
    """25분봉 기준으로 [패턴A: 눌림목 HA전환] 또는 [패턴B: 거래량 폭발 돌파]를 검사합니다."""
    if len(df_25m) < 35:
        return None

    if USE_DAILY_TREND_FILTER and not is_daily_uptrend:
        return None

    df = calculate_indicators(df_25m)

    # 한국 시간 08:55 ~ 09:05 사이는 현재 진행 중인 봉(iloc[-1])을 즉시 검사
    kst_now = datetime.now(timezone(timedelta(hours=9)))
    is_nine_window = (kst_now.hour == 8 and kst_now.minute >= 55) or (kst_now.hour == 9 and kst_now.minute <= 5)

    if is_nine_window:
        prev_closed = df.iloc[-2]
        last_closed = df.iloc[-1]
        recent_gc = df["gc_cross"].iloc[-GC_LOOKBACK:].any()
        candle_time = str(df.index[-1])
    else:
        prev_closed = df.iloc[-3]
        last_closed = df.iloc[-2]
        recent_gc = df["gc_cross"].iloc[-(GC_LOOKBACK + 1):-1].any()
        candle_time = str(df.index[-2])

    # 공통 필수 조건: 25분봉 정배열(EMA5 > EMA25) + 현재 봉 하이킨아시 양봉 + RSI 범위
    is_aligned = last_closed["ema5"] > last_closed["ema25"]
    is_ha_green = bool(last_closed["ha_bullish"])
    rsi_val = last_closed["rsi"]

    if not (is_aligned and is_ha_green):
        return None
    if pd.isna(rsi_val) or not (RSI_MIN <= rsi_val <= RSI_MAX):
        return None

    # 패턴 A: 하이킨아시 음봉 -> 양봉 전환 + 최근 6봉 이내 골든크로스
    ha_reversal = (not prev_closed["ha_bullish"]) and is_ha_green
    cond_a = ha_reversal and recent_gc and (last_closed["volume"] >= last_closed["vol_ma20"])

    # 패턴 B: 이미 하이킨아시 양봉 유지 중 거래량 2.5배 이상 폭발하며 상승 (폰즈·메타플렉스형)
    price_up = last_closed["close"] > last_closed["open"]
    vol_spike = last_closed["volume"] >= last_closed["vol_ma20"] * VOL_SPIKE_MULTIPLIER
    cond_b = is_ha_green and price_up and vol_spike

    if not (cond_a or cond_b):
        return None

    signal_type = "눌림목 HA양봉전환" if cond_a else "거래량 폭발돌파"

    return {
        "signal_type": signal_type,
        "price": last_closed["close"],
        "rsi": round(float(rsi_val), 1),
        "ema5": round(float(last_closed["ema5"]), 2),
        "candle_time": candle_time,
    }


# ==========================================
# 4. 업비트 & 빗썸 데이터 조회 모듈
# ==========================================
def get_upbit_targets() -> list[dict]:
    res = requests.get("https://api.upbit.com/v1/market/all?isDetails=false", headers=HEADERS, timeout=10).json()
    krw_markets = [m["market"] for m in res if m["market"].startswith("KRW-")]
    ticker_res = requests.get(
        f"https://api.upbit.com/v1/ticker?markets={','.join(krw_markets)}",
        headers=HEADERS,
        timeout=10,
    ).json()

    return [
        {"symbol": t["market"].replace("KRW-", ""), "market": t["market"]}
        for t in ticker_res
        if t.get("acc_trade_price_24h", 0) >= MIN_TRADE_VALUE_24H
    ]


def fetch_upbit_candles(market: str) -> tuple[pd.DataFrame, bool]:
    url_5m = f"https://api.upbit.com/v1/candles/minutes/5?market={market}&count=200"
    raw_5m = requests.get(url_5m, headers=HEADERS, timeout=10).json()
    df_5m = pd.DataFrame(raw_5m)
    df_5m["datetime"] = pd.to_datetime(df_5m["candle_date_time_kst"])
    df_5m = df_5m.set_index("datetime").sort_index()
    df_5m = df_5m.rename(columns={
        "opening_price": "open",
        "high_price": "high",
        "low_price": "low",
        "trade_price": "close",
        "candle_acc_trade_volume": "volume",
    })[["open", "high", "low", "close", "volume"]]

    df_25m = resample_to_25m(df_5m)

    is_daily_up = True
    if USE_DAILY_TREND_FILTER:
        time.sleep(0.11)
        url_day = f"https://api.upbit.com/v1/candles/days?market={market}&count=25"
        raw_day = requests.get(url_day, headers=HEADERS, timeout=10).json()
        df_day = pd.DataFrame(raw_day).iloc[::-1]
        ma20 = df_day["trade_price"].rolling(20).mean().iloc[-1]
        is_daily_up = bool(df_day["trade_price"].iloc[-1] > ma20)

    return df_25m, is_daily_up


def get_bithumb_targets() -> list[dict]:
    res = requests.get("https://api.bithumb.com/public/ticker/ALL_KRW", headers=HEADERS, timeout=10).json()
    if res.get("status") != "0000":
        return []

    targets = []
    for symbol, info in res["data"].items():
        if symbol == "date" or not isinstance(info, dict):
            continue
        if float(info.get("acc_trade_value_24H", 0)) >= MIN_TRADE_VALUE_24H:
            targets.append({"symbol": symbol, "market": f"{symbol}_KRW"})
    return targets


def fetch_bithumb_candles(symbol: str) -> tuple[pd.DataFrame, bool]:
    url_5m = f"https://api.bithumb.com/public/candlestick/{symbol}_KRW/5m"
    raw_5m = requests.get(url_5m, headers=HEADERS, timeout=10).json()
    if raw_5m.get("status") != "0000":
        return pd.DataFrame(), False

    rows = raw_5m["data"][-250:]
    df_5m = pd.DataFrame(rows, columns=["ts", "open", "close", "high", "low", "volume"])
    for col in ["open", "close", "high", "low", "volume"]:
        df_5m[col] = df_5m[col].astype(float)

    df_5m["datetime"] = pd.to_datetime(df_5m["ts"], unit="ms", utc=True).dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    df_5m = df_5m.set_index("datetime").sort_index()
    df_25m = resample_to_25m(df_5m[["open", "high", "low", "close", "volume"]])

    is_daily_up = True
    if USE_DAILY_TREND_FILTER:
        time.sleep(0.08)
        url_day = f"https://api.bithumb.com/public/candlestick/{symbol}_KRW/24h"
        raw_day = requests.get(url_day, headers=HEADERS, timeout=10).json()
        if raw_day.get("status") == "0000" and len(raw_day["data"]) >= 20:
            day_closes = pd.Series([float(r[2]) for r in raw_day["data"][-25:]])
            is_daily_up = bool(day_closes.iloc[-1] > day_closes.rolling(20).mean().iloc[-1])

    return df_25m, is_daily_up


# ==========================================
# 5. 통합 실행 메인 루프
# ==========================================
def run_unified_scan():
    matched_signals = {}

    print("=== 업비트 스캔 시작 ===")
    for item in get_upbit_targets():
        try:
            df_25m, is_daily_up = fetch_upbit_candles(item["market"])
            sig = evaluate_signal(df_25m, is_daily_up)
            if sig:
                matched_signals.setdefault(item["symbol"], {})["업비트"] = sig
            time.sleep(0.11)
        except Exception as e:
            print(f"[업비트 오류 - {item['symbol']}] {e}")

    print("=== 빗썸 스캔 시작 ===")
    for item in get_bithumb_targets():
        try:
            df_25m, is_daily_up = fetch_bithumb_candles(item["symbol"])
            sig = evaluate_signal(df_25m, is_daily_up)
            if sig:
                matched_signals.setdefault(item["symbol"], {})["빗썸"] = sig
            time.sleep(0.1)
        except Exception as e:
            print(f"[빗썸 오류 - {item['symbol']}] {e}")

    for symbol, exchanges in matched_signals.items():
        ex_names = " + ".join(exchanges.keys())
        is_both = len(exchanges) == 2
        sample = next(iter(exchanges.values()))

        title = f"{'🔥[동시포착] ' if is_both else ''}[{ex_names}] {symbol} ({sample['signal_type']})"
        body = (
            f"종목: {symbol} ({ex_names})\n"
            f"포착유형: {sample['signal_type']}\n"
            f"기준봉: {sample['candle_time']}\n"
            f"가격: {sample['price']:,}원 | RSI: {sample['rsi']}"
        )
        print(f"포착 -> {title}")
        send_ntfy(title, body, priority="urgent" if is_both else "high")


if __name__ == "__main__":
    run_unified_scan()
