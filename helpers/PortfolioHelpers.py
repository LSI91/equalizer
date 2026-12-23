# -*- coding: utf-8 -*-
"""
Created on Sun Nov  3 13:52:49 2024

@author: loics
"""
try:
    import cvxpy as cp
except Exception:
    cp = None
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
import seaborn as sns
import sys 
import os
import glob
import re

# Bloomberg API (blpapi) is required for historical/last price fetching
try:
    import blpapi
except Exception:
    blpapi = None

from . import runtime


def load_driver():
    sys.path.append(r"C:\Users\loics\OneDrive\Documents\GitHub\portviz\geckodriver")
    
    firefox_binary_path = r"C:\Program Files\Mozilla Firefox\firefox.exe"
    gecko_path = r"C:\Users\Lolo\OneDrive\Documents\GitHub\portviz\geckodriver\geckodriver.exe"
    # gecko_path = r"C:\Users\loics\OneDrive\Documents\GitHub\portviz\geckodriver\geckodriver.exe"
    options = Options()
    options.binary_location = firefox_binary_path 
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
    options.headless = True
    
    service = Service(executable_path=gecko_path)
    driver = webdriver.Firefox(service=service, options=options)
    return driver


cookie_accepted = False

def accept_cookies(driver):
    global cookie_accepted
    if not cookie_accepted:
        try:
            WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.XPATH, "//button[contains(text(), 'Accept')]"))
            ).click()
            print("Accepted cookies.")
            cookie_accepted = True
        except Exception as e:
            print("No cookie popup or failed to click Accept All:", e)


def get_financial_data(driver, ticker):
    url = f"https://finance.yahoo.com/quote/{ticker}/key-statistics?p={ticker}"
    driver.get(url)
    accept_cookies(driver)
    time.sleep(1)

    data = {"Ticker": ticker}
    try:
        rows = driver.find_elements(By.XPATH, "//table[contains(@class, 'table yf-1cqapi1')]//tr")
        for row in rows:
            cells = row.find_elements(By.TAG_NAME, "td")
            if len(cells) >= 2:
                label = cells[0].text
                current_value = cells[1].text
                data[label] = current_value
    except Exception as e:
        print(f"Error retrieving data for {ticker}: {e}")
    
    return data

def _normalize_bbg_identifier(sec: str) -> str:
    # If looks like an ISIN (2 letters + 10 alphanumerics), use Bloomberg ISIN syntax 'ISIN/<code>'
    try:
        s = str(sec).strip()
    except Exception:
        return str(sec)
    if re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]", s):
        # Bloomberg RefData expects 'ISIN/<code>'
        return f"/isin/{str(s).strip().upper()}"
    return s


def get_px_last(tickers):
    """Return a one-row DataFrame with PX_LAST for each security provided (supports ISIN).

    Special cases:
    - 'CHFCHF Curncy' is NOT sent to Bloomberg and always returns price 1.0 locally.
    """
    if isinstance(tickers, str):
        tickers = [tickers]

    # Normalize identifiers (convert ISINs to Bloomberg ISIN syntax) but keep original order
    original_order = list(tickers)
    norm_tickers = [_normalize_bbg_identifier(t) for t in tickers]

    # Handle special tickers locally
    special_prices = {"CHFCHF Curncy": 1.0}

    # Build the list to request from Bloomberg (exclude special handled locally)
    to_request = [t for t in norm_tickers if t not in special_prices]

    last_prices = {}
    # Pre-fill special prices
    for t in norm_tickers:
        if t in special_prices:
            last_prices[t] = special_prices[t]

    if to_request:
        if blpapi is None:
            # Fallback: try to resolve common FX pairs via yfinance, others -> NaN
            try:
                import yfinance as yf
            except ImportError:
                yf = None
            for t in to_request:
                val = np.nan
                # Handle common Bloomberg FX pair syntax like 'USDCHF Curncy'
                m = re.fullmatch(r"([A-Z]{3})([A-Z]{3})\s+Curncy", str(t))
                if m and yf is not None:
                    y_ticker = f"{m.group(1)}{m.group(2)}=X"
                    try:
                        df_fx = yf.download(tickers=y_ticker, period="1M", interval="1d", progress=False, auto_adjust=False, threads=True)
                        # Prefer Adj Close then Close
                        if not df_fx.empty:
                            if 'Adj Close' in df_fx.columns:
                                series = df_fx['Adj Close'].dropna()
                            else:
                                series = df_fx['Close'].dropna()
                            if not series.empty:
                                val = float(series.iloc[-1])
                    except Exception:
                        val = np.nan
                last_prices[str(t)] = val
        else:
            session = blpapi.Session()
            if not session.start():
                raise RuntimeError("Failed to start Bloomberg API session")
            if not session.openService("//blp/refdata"):
                session.stop()
                raise RuntimeError("Failed to open Bloomberg service //blp/refdata")
            service = session.getService("//blp/refdata")
            request = service.createRequest("ReferenceDataRequest")

            sec_el = request.getElement("securities")
            for t in to_request:
                sec_el.appendValue(str(t))
            fld_el = request.getElement("fields")
            fld_el.appendValue("PX_LAST")

            session.sendRequest(request)

            try:
                while True:
                    ev = session.nextEvent()
                    for msg in ev:
                        if msg.hasElement("securityData"):
                            sec_data_array = msg.getElement("securityData")
                            for i in range(sec_data_array.numValues()):
                                sec_data = sec_data_array.getValueAsElement(i)
                                sec_name = sec_data.getElementAsString("security")
                                if sec_data.hasElement("securityError"):
                                    # mark missing if error
                                    last_prices.setdefault(sec_name, np.nan)
                                    continue
                                fd = sec_data.getElement("fieldData")
                                if fd.hasElement("PX_LAST"):
                                    try:
                                        last_prices[sec_name] = fd.getElementAsFloat64("PX_LAST")
                                    except Exception:
                                        try:
                                            val_str = fd.getElementAsString("PX_LAST")
                                            last_prices[sec_name] = float(val_str)
                                        except Exception:
                                            last_prices[sec_name] = np.nan
                                else:
                                    last_prices[sec_name] = np.nan
                    if ev.eventType() == blpapi.Event.RESPONSE:
                        break
            finally:
                session.stop()

    # Ensure every normalized ticker has a value
    for t in norm_tickers:
        last_prices.setdefault(t, np.nan)

    # Return one-row DataFrame with columns in the same order as input (normalized names)
    df = pd.DataFrame([[last_prices.get(t) for t in norm_tickers]], columns=norm_tickers)
    return df
    

def get_bbg_reference_fields(tickers, fields):
    """
    Lightweight Bloomberg ReferenceDataRequest for arbitrary fields.

    Example:
        get_bbg_reference_fields(
            ["CSPX LN Equity", "SOXX UQ Equity"],
            ["PX_LAST", "CHG_PCT_1D", "CHG_PCT_2D", "CHG_PCT_5D"]
        )

    Returns:
        DataFrame with columns: Ticker, requested fields...

    Notes:
        - Inputs can be Bloomberg tickers or ISINs.
        - Raw ISINs are normalized to Bloomberg '/isin/...' syntax.
        - The output Ticker column uses Bloomberg's returned security label.
          For this app, attribution inputs should already be canonical tickers
          because concatenate_portfolio_csvs() resolves ISINs before returning.
    """
    if isinstance(tickers, str):
        tickers = [tickers]

    if isinstance(fields, str):
        fields = [fields]

    tickers = [str(t).strip() for t in tickers if pd.notna(t) and str(t).strip()]
    fields = [str(f).strip() for f in fields if str(f).strip()]

    seen = set()
    ordered_tickers = []
    for t in tickers:
        if t not in seen:
            ordered_tickers.append(t)
            seen.add(t)

    bbg_tickers = [_normalize_bbg_identifier(t) for t in ordered_tickers]
    columns = ["Ticker"] + fields

    if blpapi is None:
        return pd.DataFrame(columns=columns)

    session = blpapi.Session()

    if not session.start():
        raise RuntimeError("Failed to start Bloomberg API session")

    if not session.openService("//blp/refdata"):
        session.stop()
        raise RuntimeError("Failed to open Bloomberg service //blp/refdata")

    service = session.getService("//blp/refdata")
    request = service.createRequest("ReferenceDataRequest")

    sec_el = request.getElement("securities")
    for t in bbg_tickers:
        sec_el.appendValue(str(t))

    fld_el = request.getElement("fields")
    for f in fields:
        fld_el.appendValue(str(f))

    session.sendRequest(request)

    rows = []

    try:
        while True:
            ev = session.nextEvent()

            for msg in ev:
                if not msg.hasElement("securityData"):
                    continue

                sec_data_array = msg.getElement("securityData")

                for i in range(sec_data_array.numValues()):
                    sec_data = sec_data_array.getValueAsElement(i)
                    sec_name = sec_data.getElementAsString("security")
                    row = {"Ticker": sec_name}

                    if sec_data.hasElement("securityError"):
                        for f in fields:
                            row[f] = np.nan
                        rows.append(row)
                        continue

                    fd = sec_data.getElement("fieldData")

                    for f in fields:
                        try:
                            if fd.hasElement(f):
                                try:
                                    row[f] = fd.getElementAsFloat64(f)
                                except Exception:
                                    try:
                                        row[f] = fd.getElementAsString(f)
                                    except Exception:
                                        row[f] = np.nan
                            else:
                                row[f] = np.nan
                        except Exception:
                            row[f] = np.nan

                    rows.append(row)

            if ev.eventType() == blpapi.Event.RESPONSE:
                break

    finally:
        session.stop()

    df = pd.DataFrame(rows)

    for c in columns:
        if c not in df.columns:
            df[c] = np.nan

    return df[columns]

currency_map = {
        "SW": "CHF",
        "AS": "EUR",  
        }

def get_currency(ticker):
    # Split ticker by "." to get suffix, if any
    parts = ticker.split(".")
    suffix = parts[1] if len(parts) > 1 else None
    
    return currency_map.get(suffix, "USD")


def retrieve_metrics(driver, tickers):
    positions_path = r"C:\Users\Lolo\OneDrive\Documents\GitHub\portviz\PortfolioPositions.xlsx"
    df_positions = pd.read_excel(positions_path)
    tickers = list(df_positions['Ticker'])
    
    all_data = []
    for ticker in tickers:
        data = get_financial_data(ticker)
        all_data.append(data)
        print(data)
    
    # driver.quit()
    
    df_metrics = pd.DataFrame.from_dict(all_data)
    df_metrics.to_csv('PortfolioMetrics.csv')
    return df_metrics

    

def retrieve_px(driver, tickers):
    all_px_data = []
    for ticker in tickers:
        data = get_px_last(driver, ticker)
        all_px_data.append(data)
        print(f"Data for {ticker}: {data}")
    
    df_px = pd.DataFrame.from_dict(all_px_data)
    df_px.to_csv('PortfolioLastPx.csv')
    return df_px



def fetch_data_from_yahoo(tickers, start_date="2023-01-01", end_date="2024-01-01", session=None):
    """
    Historical data fetcher with Bloomberg-first and Yahoo Finance fallback.
    - tickers: list[str] or str. If blpapi is available, Bloomberg identifiers are supported (incl. ISINs).
               If not, they are treated as Yahoo tickers (e.g., '^GSPC', 'AAPL').
    - start_date, end_date: YYYY-MM-DD or pandas-parsable date strings.
    - session: optional pre-opened Bloomberg session to reuse. When provided the
               session is NOT started or stopped here (the caller owns it).
    Returns: DataFrame indexed by date with one column per security.
    """
    # Normalize inputs
    if isinstance(tickers, str):
        tickers = [tickers]
    if not isinstance(tickers, (list, tuple)):
        raise TypeError("tickers must be a string or a list/tuple of strings")
    if runtime.is_stored():
        raise runtime.OfflineDataError("Stored data mode: history comes from the dataset only; no external fetch.")

    # Try Bloomberg path if available
    if blpapi is not None:
        try:
            # Normalize identifiers (convert ISINs to Bloomberg ISIN syntax)
            bbg_tickers = [_normalize_bbg_identifier(t) for t in tickers]

            # Format dates for Bloomberg (YYYYMMDD)
            start_yyyymmdd = pd.to_datetime(start_date).strftime("%Y%m%d")
            end_yyyymmdd = pd.to_datetime(end_date).strftime("%Y%m%d")

            own_session = False
            if session is None:
                session = blpapi.Session()
                if not session.start():
                    raise RuntimeError("Failed to start Bloomberg API session")
                if not session.openService("//blp/refdata"):
                    session.stop()
                    raise RuntimeError("Failed to open Bloomberg service //blp/refdata")
                own_session = True

            service = session.getService("//blp/refdata")
            request = service.createRequest("HistoricalDataRequest")

            sec_el = request.getElement("securities")
            for t in bbg_tickers:
                sec_el.appendValue(str(t))

            fld_el = request.getElement("fields")
            field_name = "PX_LAST"
            fld_el.appendValue(field_name)

            request.set("periodicityAdjustment", "ACTUAL")
            request.set("periodicitySelection", "DAILY")
            request.set("startDate", start_yyyymmdd)
            request.set("endDate", end_yyyymmdd)
            request.set("nonTradingDayFillOption", "ACTIVE_DAYS_ONLY")

            # Send request and collect responses
            session.sendRequest(request)

            frames = []
            try:
                while True:
                    ev = session.nextEvent()
                    for msg in ev:
                        if msg.hasElement("securityData"):
                            sec_data = msg.getElement("securityData")
                            sec_name = sec_data.getElementAsString("security")
                            if sec_data.hasElement("securityError"):
                                # Skip securities with errors
                                continue
                            fd = sec_data.getElement("fieldData")
                            dates = []
                            values = []
                            for i in range(fd.numValues()):
                                item = fd.getValueAsElement(i)
                                d = item.getElementAsDatetime("date")
                                val = np.nan
                                if item.hasElement(field_name):
                                    try:
                                        val = item.getElementAsFloat64(field_name)
                                    except Exception:
                                        try:
                                            val_str = item.getElementAsString(field_name)
                                            val = float(val_str)
                                        except Exception:
                                            val = np.nan
                                dates.append(pd.to_datetime(d))
                                values.append(val)
                            if dates:
                                s = pd.Series(values, index=pd.DatetimeIndex(dates), name=sec_name)
                                frames.append(s)
                    if ev.eventType() == blpapi.Event.RESPONSE:
                        break
            finally:
                if own_session:
                    session.stop()

            if frames:
                return pd.concat(frames, axis=1).sort_index()
        except Exception:
            pass

    # Yahoo Finance fallback
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Data retrieval requires either 'blpapi' (Bloomberg) or 'yfinance'. Install yfinance with: pip install yfinance")

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    data = yf.download(tickers=tickers, start=start_dt, end=end_dt, progress=False, auto_adjust=False, threads=True)

    def _extract_close(df: pd.DataFrame) -> pd.DataFrame:
        if isinstance(df.columns, pd.MultiIndex):
            # Prefer Adj Close, fallback to Close
            if ('Adj Close' in df.columns.get_level_values(0)):
                sub = df['Adj Close']
            elif ('Close' in df.columns.get_level_values(0)):
                sub = df['Close']
            else:
                # if neither present, take the last level per symbol arbitrarily
                lvl0 = df.columns.levels[0][0]
                sub = df[lvl0]
        else:
            # Single field; assume it's the price series
            sub = df
        return sub

    px = _extract_close(data)
    # Ensure we always return a DataFrame with one column per input ticker (order preserved where possible)
    if isinstance(px, pd.Series):
        px = px.to_frame(name=tickers[0])
    else:
        # Reindex columns to given tickers when possible
        cols = [c for c in tickers if c in px.columns]
        # include any extra columns yfinance might return
        cols += [c for c in px.columns if c not in cols]
        px = px.loc[:, cols]

    px = px.sort_index()
    return px

def calculate_returns(df):
    returns = df.pct_change().dropna()
    returns = returns.fillna(0)
    return returns

def var_cvar_with_fixed_weights(returns, weights, confidence_level=0.95):
    portfolio_returns = returns.dot(weights)
    
    var = np.quantile(portfolio_returns, 1 - confidence_level)
    
    cvar = portfolio_returns[portfolio_returns <= var].mean()
    
    return var, cvar

def var_cvar_from_port_returns(returns, confidence_level=0.95):
    portfolio_returns = returns
    
    var = np.quantile(portfolio_returns, 1 - confidence_level)
    
    cvar = portfolio_returns[portfolio_returns <= var].mean()
    
    return var, cvar

def correlation_matrix(returns):
    corr_matrix = returns.corr()
    
    plt.figure(figsize=(10, 7))
    
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", 
                xticklabels=returns.columns, yticklabels=returns.columns)
    
    plt.title("Correlation Matrix")
    
    return corr_matrix

def optimize_portfolio(returns, target_return=0.001, max_drawdown_limit=0.2):
    n = returns.shape[1]  # Number of assets
    T = returns.shape[0]  # Number of time periods
    
    cov_matrix = returns.cov().values  
    mean_returns = returns.mean().values
    
    weights = cp.Variable(n)
    
    portfolio_returns = returns.values @ weights
    cumulative_returns = cp.cumsum(portfolio_returns)
    peak = cp.Variable(T)
    drawdown = cp.Variable(T)

    portfolio_variance = cp.quad_form(weights, cov_matrix)
    objective = cp.Minimize(portfolio_variance)

    constraints = [
        cp.sum(weights) == 1,                # Weights must sum to 1
        weights >= 0,                        # No short-selling
        mean_returns @ weights >= target_return  # Return constraint
    ]
    
    constraints += [
        peak[0] == cumulative_returns[0],  
        drawdown[0] >= peak[0] - cumulative_returns[0],
        drawdown[0] >= 0
    ]
    for t in range(1, T):
        constraints += [
            peak[t] >= peak[t - 1],
            peak[t] >= cumulative_returns[t],
            drawdown[t] >= peak[t] - cumulative_returns[t],
            drawdown[t] >= 0
        ]
    
    constraints += [cp.max(drawdown) <= max_drawdown_limit]

    problem = cp.Problem(objective, constraints)
    problem.solve()

    if problem.status == 'optimal':
        optimized_weights = weights.value
        max_drawdown = np.max(drawdown.value)
    else:
        optimized_weights = None
        max_drawdown = None
    
    return optimized_weights, max_drawdown


def get_portfolio_analysis(tickers, fields=None):
    """
    Fetch portfolio analysis fields for given Bloomberg securities via blpapi.
    Accepts Bloomberg tickers or ISINs (ISINs are normalized to 'ISIN/<code>').
    Returns a DataFrame with one row per security and the requested fields as columns.
    If blpapi is unavailable, returns an empty DataFrame with the requested columns.

    Enhancement: The Ticker column is populated with PARSEKYABLE_DES (full Bloomberg ticker
    like 'IBM US Equity') when available so the pipeline "uses only tickers" even when
    inputs are ISINs.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    if fields is None:
        fields = [
            "GICS_SECTOR_NAME",
            "GICS_INDUSTRY_GROUP_NAME",
            "PE_RATIO",
            "MOV_AVG_200D",
            "MOV_AVG_100D",
            "MOV_AVG_50D",
            "3MTH_IMPVOL_100.0%MNY_DF",
        ]
    # Ensure unique tickers and preserve order
    seen = set()
    ordered_tickers = []
    for t in tickers:
        if t not in seen:
            ordered_tickers.append(t)
            seen.add(t)

    # Normalize identifiers (convert ISINs to Bloomberg ISIN syntax)
    ordered_tickers = [_normalize_bbg_identifier(t) for t in ordered_tickers]

    # Ensure PARSEKYABLE_DES is requested so we can label rows with human-readable tickers
    request_fields = list(fields)
    if "PARSEKYABLE_DES" not in request_fields:
        request_fields.append("PARSEKYABLE_DES")

    columns = ["Ticker"] + fields

    if blpapi is None:
        # Return empty DataFrame with columns if Bloomberg API is not available
        return pd.DataFrame(columns=columns)

    session = blpapi.Session()
    if not session.start():
        raise RuntimeError("Failed to start Bloomberg API session")
    if not session.openService("//blp/refdata"):
        session.stop()
        raise RuntimeError("Failed to open Bloomberg service //blp/refdata")
    service = session.getService("//blp/refdata")
    request = service.createRequest("ReferenceDataRequest")

    sec_el = request.getElement("securities")
    for t in ordered_tickers:
        sec_el.appendValue(str(t))
    fld_el = request.getElement("fields")
    for f in request_fields:
        fld_el.appendValue(str(f))

    session.sendRequest(request)

    rows = []
    try:
        while True:
            ev = session.nextEvent()
            for msg in ev:
                if msg.hasElement("securityData"):
                    sec_data_array = msg.getElement("securityData")
                    for i in range(sec_data_array.numValues()):
                        sec_data = sec_data_array.getValueAsElement(i)
                        # Default security name (e.g., might be 'ISIN/..@BGN')
                        sec_name = sec_data.getElementAsString("security")
                        row = {"Ticker": sec_name}
                        if sec_data.hasElement("securityError"):
                            # Populate NaNs for errored securities
                            for f in fields:
                                row[f] = np.nan
                            rows.append(row)
                            continue
                        fd = sec_data.getElement("fieldData")
                        # Prefer PARSEKYABLE_DES for Ticker if available
                        try:
                            if fd.hasElement("PARSEKYABLE_DES"):
                                row["Ticker"] = fd.getElementAsString("PARSEKYABLE_DES")
                        except Exception:
                            pass
                        # Populate requested fields
                        for f in fields:
                            try:
                                if fd.hasElement(f):
                                    # Try float, fallback to string
                                    try:
                                        row[f] = fd.getElementAsFloat64(f)
                                    except Exception:
                                        try:
                                            row[f] = fd.getElementAsString(f)
                                        except Exception:
                                            row[f] = np.nan
                                else:
                                    row[f] = np.nan
                            except Exception:
                                row[f] = np.nan
                        rows.append(row)
            if ev.eventType() == blpapi.Event.RESPONSE:
                break
    finally:
        session.stop()

    df = pd.DataFrame(rows)
    # Ensure columns order
    missing_cols = [c for c in columns if c not in df.columns]
    for c in missing_cols:
        df[c] = np.nan
    return df[columns]



def get_fund_type(tickers, fields=None):
    """
    Fetch fund type fields for Bloomberg securities via blpapi.

    Important fixes for this app:
    - Inputs can be full Bloomberg tickers or raw ISINs.
    - Raw ISINs are normalized to Bloomberg '/isin/...' request syntax.
    - Output Ticker is canonicalized using PARSEKYABLE_DES where possible,
      so '/isin/IE00B5BMR087' becomes something like 'CSPX LN Equity'.
    """
    if isinstance(tickers, str):
        tickers = [tickers]

    if fields is None:
        fields = ["FUND_TYP"]

    seen = set()
    ordered_tickers = []
    for t in tickers:
        t = str(t).strip()
        if not t or t.lower() == "nan":
            continue
        if t not in seen:
            ordered_tickers.append(t)
            seen.add(t)

    ordered_tickers = [_normalize_bbg_identifier(t) for t in ordered_tickers]

    request_fields = list(fields)
    if "PARSEKYABLE_DES" not in request_fields:
        request_fields.append("PARSEKYABLE_DES")

    columns = ["Ticker"] + fields

    if blpapi is None:
        return pd.DataFrame(columns=columns)

    session = blpapi.Session()
    if not session.start():
        raise RuntimeError("Failed to start Bloomberg API session")

    if not session.openService("//blp/refdata"):
        session.stop()
        raise RuntimeError("Failed to open Bloomberg service //blp/refdata")

    service = session.getService("//blp/refdata")
    request = service.createRequest("ReferenceDataRequest")

    sec_el = request.getElement("securities")
    for t in ordered_tickers:
        sec_el.appendValue(str(t))

    fld_el = request.getElement("fields")
    for f in request_fields:
        fld_el.appendValue(str(f))

    session.sendRequest(request)

    rows = []

    try:
        while True:
            ev = session.nextEvent()

            for msg in ev:
                if not msg.hasElement("securityData"):
                    continue

                sec_data_array = msg.getElement("securityData")

                for i in range(sec_data_array.numValues()):
                    sec_data = sec_data_array.getValueAsElement(i)
                    sec_name = sec_data.getElementAsString("security")
                    row = {"Ticker": sec_name}

                    if sec_data.hasElement("securityError"):
                        for f in fields:
                            row[f] = np.nan
                        rows.append(row)
                        continue

                    fd = sec_data.getElement("fieldData")

                    try:
                        if fd.hasElement("PARSEKYABLE_DES"):
                            parsekyable = fd.getElementAsString("PARSEKYABLE_DES")
                            if parsekyable:
                                row["Ticker"] = parsekyable
                    except Exception:
                        pass

                    for f in fields:
                        try:
                            if fd.hasElement(f):
                                try:
                                    row[f] = fd.getElementAsFloat64(f)
                                except Exception:
                                    try:
                                        row[f] = fd.getElementAsString(f)
                                    except Exception:
                                        row[f] = np.nan
                            else:
                                row[f] = np.nan
                        except Exception:
                            row[f] = np.nan

                    rows.append(row)

            if ev.eventType() == blpapi.Event.RESPONSE:
                break

    finally:
        session.stop()

    df = pd.DataFrame(rows)

    for c in columns:
        if c not in df.columns:
            df[c] = np.nan

    df = df[columns]
    df["Ticker"] = df["Ticker"].astype(str).str.strip()

    return df

# ------------------ Portfolio CSV helpers (concatenate / clean) ------------------


def get_full_bbg_tickers_from_isins(identifiers):
    """
    Resolve full Bloomberg tickers (e.g., 'IBM US Equity') from a list of identifiers.

    - If an item looks like an ISIN, it will be queried via Bloomberg RefData using
      the field 'PARSEKYABLE_DES'.
    - Non-ISIN items (e.g., already-Bloomberg tickers like 'USDCHF Curncy') are returned as-is.
    - Duplicates are preserved in order of first occurrence in the input, but the
      mapping is resolved only once per unique identifier for efficiency.
    - If blpapi is unavailable, ISINs are left unchanged (returned as the original string).

    Returns: list[str] of same length/order as the input.
    """
    if isinstance(identifiers, str):
        identifiers = [identifiers]

    # Helper to detect ISIN quickly
    def _is_isin(val: str):
        try:
            s = str(val).strip().upper()
        except Exception:
            return False
        return bool(re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]", s))

    # Prepare mapping for unique items
    uniq = []
    for it in identifiers:
        if it not in uniq:
            uniq.append(it)

    # Map of original identifier -> resolved full ticker
    resolved = {}

    # Pre-fill non-ISINs as themselves
    for it in uniq:
        if not _is_isin(it):
            resolved[it] = str(it).strip()

    # Collect ISINs to query
    isins_to_query = [it for it in uniq if it not in resolved]

    if isins_to_query and blpapi is not None:
        # Normalize to Bloomberg ISIN syntax
        bbg_isins = [f"/isin/{str(x).strip().upper()}" for x in isins_to_query]
        session = blpapi.Session()
        if not session.start():
            # On failure, fall back to original strings
            for it in isins_to_query:
                resolved[it] = str(it).strip()
        else:
            try:
                if not session.openService("//blp/refdata"):
                    for it in isins_to_query:
                        resolved[it] = str(it).strip()
                else:
                    service = session.getService("//blp/refdata")
                    request = service.createRequest("ReferenceDataRequest")
                    sec_el = request.getElement("securities")
                    for s in bbg_isins:
                        sec_el.appendValue(s)
                    fld_el = request.getElement("fields")
                    fld_el.appendValue("EQY_PRIM_SECURITY_TICKER")
                    fld_el.appendValue("EQY_PRIM_SECURITY_PRIM_EXCH")
                    fld_el.appendValue("MARKET_SECTOR_DES")

                    session.sendRequest(request)

                    # Map returned securities back to the original ISIN using the
                    # security's own returned identifier (e.g. "/isin/US79466L3024")
                    # rather than a positional counter. Bloomberg may split the
                    # response across multiple messages and is not guaranteed to
                    # preserve request order, so positional mapping can desync the
                    # resolved ticker from its source row.
                    isin_lookup = {
                        f"/isin/{str(it).strip().upper()}": it
                        for it in isins_to_query
                    }

                    while True:
                        ev = session.nextEvent()
                        for msg in ev:
                            if msg.hasElement("securityData"):
                                sec_data_array = msg.getElement("securityData")
                                for i in range(sec_data_array.numValues()):
                                    sec_data = sec_data_array.getValueAsElement(i)

                                    # Authoritative mapping: use the returned
                                    # security label to find the original ISIN.
                                    returned_sec = None
                                    try:
                                        returned_sec = sec_data.getElementAsString("security")
                                    except Exception:
                                        returned_sec = None

                                    original_isin = None
                                    if returned_sec is not None:
                                        original_isin = isin_lookup.get(str(returned_sec).strip())
                                        if original_isin is None:
                                            original_isin = isin_lookup.get(
                                                str(returned_sec).strip().upper()
                                            )

                                    if original_isin is None:
                                        continue

                                    if sec_data.hasElement("securityError"):
                                        # Cannot resolve -> keep original
                                        resolved[original_isin] = str(original_isin).strip()
                                        continue
                                    fd = sec_data.getElement("fieldData")
                                    full_ticker = None
                                    if fd.hasElement("EQY_PRIM_SECURITY_TICKER") and fd.hasElement("EQY_PRIM_SECURITY_PRIM_EXCH") and fd.hasElement("MARKET_SECTOR_DES"):
                                        try:
                                            ticker = fd.getElementAsString("EQY_PRIM_SECURITY_TICKER")
                                            exch = fd.getElementAsString("EQY_PRIM_SECURITY_PRIM_EXCH")
                                            sector = fd.getElementAsString("MARKET_SECTOR_DES")
                                            full_ticker = f"{ticker} {exch} {sector}"
                                        except Exception:
                                            full_ticker = None
                                    resolved[original_isin] = full_ticker or str(original_isin).strip()
                        if ev.eventType() == blpapi.Event.RESPONSE:
                            break

                    # Any ISIN not present in the responses keeps its original value.
                    for it in isins_to_query:
                        resolved.setdefault(it, str(it).strip())
            finally:
                session.stop()
    else:
        # No blpapi available or nothing to query -> leave ISINs as-is
        for it in isins_to_query:
            resolved[it] = str(it).strip()

    # Build output list preserving original order and multiplicity
    return [resolved.get(it, str(it).strip()) for it in identifiers]

def get_ticker_and_exch_from_isins(identifiers, add_equity: bool = True):
    """
    Resolve Bloomberg TICKER_AND_EXCH_CODE from a list (or single str) of ISINs and
    optionally append " Equity" to make it pipeline-ready (e.g., "IBM US Equity").

    Behavior:
    - If an item is not an ISIN, it is returned unchanged.
    - Order and multiplicity of the input are preserved.
    - If blpapi is unavailable or a lookup fails, the original identifier is returned.

    Parameters:
    - identifiers: str | list[str]
    - add_equity: bool = True -> append " Equity" to returned values that look like
      ticker+exchange codes and don't already end with "Equity".

    Returns: list[str] of same length/order as input (or a single string if input was str).
    """
    # Normalize input to list while tracking if single input was provided
    single_input = False
    if isinstance(identifiers, str):
        single_input = True
        identifiers = [identifiers]

    # Quick ISIN detector
    def _is_isin(val: str):
        try:
            s = str(val).strip().upper()
        except Exception:
            return False
        return bool(re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]", s))

    # Create unique list preserving order
    uniq = []
    for it in identifiers:
        if it not in uniq:
            uniq.append(it)

    # Prepare resolution map
    resolved = {}

    # Pre-fill non-ISIN items with themselves
    for it in uniq:
        if not _is_isin(it):
            resolved[it] = str(it).strip()

    # Gather ISINs to query
    isins_to_query = [it for it in uniq if it not in resolved]

    if isins_to_query and 'blpapi' in globals() and blpapi is not None:
        bbg_isins = [f"/isin/{str(x).strip().upper()}" for x in isins_to_query]
        session = blpapi.Session()
        if not session.start():
            for it in isins_to_query:
                resolved[it] = str(it).strip()
        else:
            try:
                if not session.openService("//blp/refdata"):
                    for it in isins_to_query:
                        resolved[it] = str(it).strip()
                else:
                    service = session.getService("//blp/refdata")
                    request = service.createRequest("ReferenceDataRequest")
                    sec_el = request.getElement("securities")
                    for s in bbg_isins:
                        sec_el.appendValue(s)
                    fld_el = request.getElement("fields")
                    fld_el.appendValue("TICKER_AND_EXCH_CODE")

                    session.sendRequest(request)

                    idx = 0
                    while True:
                        ev = session.nextEvent()
                        for msg in ev:
                            if msg.hasElement("securityData"):
                                sec_data_array = msg.getElement("securityData")
                                for i in range(sec_data_array.numValues()):
                                    sec_data = sec_data_array.getValueAsElement(i)
                                    original_isin = isins_to_query[idx] if idx < len(isins_to_query) else None
                                    idx += 1
                                    if original_isin is None:
                                        continue
                                    if sec_data.hasElement("securityError"):
                                        resolved[original_isin] = str(original_isin).strip()
                                        continue
                                    fd = sec_data.getElement("fieldData")
                                    code = None
                                    if fd.hasElement("TICKER_AND_EXCH_CODE"):
                                        try:
                                            code = fd.getElementAsString("TICKER_AND_EXCH_CODE")
                                        except Exception:
                                            code = None
                                    # Build final value
                                    val = (code or str(original_isin).strip())
                                    if add_equity:
                                        if isinstance(val, str) and not val.endswith("Equity") and re.fullmatch(r"^[A-Z0-9]+\s+[A-Z]{2,3}$", val):
                                            val = f"{val} Equity"
                                    resolved[original_isin] = val
                        if ev.eventType() == blpapi.Event.RESPONSE:
                            break
            finally:
                session.stop()
    else:
        # No blpapi or nothing to query: fall back
        for it in isins_to_query:
            resolved[it] = str(it).strip()

    # Build output preserving input order
    out = [resolved.get(it, str(it).strip()) for it in identifiers]
    return out[0] if single_input else out


def get_combined_portfolio_tickers(lookthrough_enabled=False, portfolios=None) -> list:
    """
    Read combined portfolios from uploads/portfolios, clean rows according to existing
    helpers, and return a deduplicated list of Bloomberg tickers for the securities.

    Preference order for identifier source columns:
    1) 'Ticker' if already present and non-empty
    2) 'ISIN / IBAN' otherwise

    If the values look like ISINs, they are resolved to full Bloomberg tickers using
    get_full_bbg_tickers_from_isins(). Special currency tickers like 'USDCHF Curncy'
    will pass through unchanged.

    Returns: list[str] of unique tickers, preserving first occurrence order.
    """
    print(f"looking through {lookthrough_enabled}...")
    df = concatenate_portfolio_csvs(lookthrough_enabled=lookthrough_enabled, portfolios=portfolios)
    print(df)
    if df.empty:
        return []

    # Clean/normalize per existing rules
    df = assign_ticker_for_short_term_investments(df)
    df = remove_equity_put_options(df)
    df = remove_fixed_advance_rows(df)

    # Choose source column
    src_col = None
    for cand in ["Ticker", "ISIN / IBAN"]:
        if cand in df.columns:
            src_col = cand
            break
    if src_col is None:
        return []

    ids = (
        df[src_col]
        .astype(str)
        .str.strip()
        .replace({"": np.nan, "?": np.nan})
        .dropna()
        .tolist()
    )

    # Deduplicate preserving order
    seen = set()
    ordered_ids = []
    for x in ids:
        if x not in seen:
            ordered_ids.append(x)
            seen.add(x)
    print(ordered_ids)
    # Resolve ISINs to full BBG tickers
    tickers = get_full_bbg_tickers_from_isins(ordered_ids)
    print(tickers)
    seen2 = set()
    out = []
    for t in tickers:
        if t not in seen2:
            out.append(t)
            seen2.add(t)
    return out

import os
import glob
import unicodedata
import pandas as pd

# Equity scope of this repo: only rows filed under these bank-statement
# categories (level-2 headers of the portfolio xlsx exports) are kept.
EQUITY_CATEGORIES = ("Actions", "Produit structuré action", "Fonds actions")
# Structured products are quoted in percent of nominal; Qty holds the nominal.
PERCENT_QUOTED_CATEGORIES = ("Produit structuré action",)
PORTFOLIO_FILE_PATTERNS = ("*.xlsx", "*.csv")
# Columns that describe a unit (price, quoting convention) and must not be summed
# when the same security is aggregated across portfolios.
NON_ADDITIVE_COLUMNS = ("Price factor", "Market price")


def _normalize_label(value) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(text.lower().split())


_EQUITY_CATEGORY_KEYS = {_normalize_label(c) for c in EQUITY_CATEGORIES}
_PERCENT_QUOTED_KEYS = {_normalize_label(c) for c in PERCENT_QUOTED_CATEGORIES}


def default_portfolios_dir() -> str:
    live = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads", "portfolios")
    return runtime.user_path("portfolios", live)


def default_etf_dir() -> str:
    live = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads", "etf")
    return runtime.user_path("etf", live)


def list_portfolio_files(path=None) -> list:
    """Return sorted portfolio file names (xlsx/csv) found in uploads/portfolios."""
    path = path or default_portfolios_dir()
    names = set()
    for pattern in PORTFOLIO_FILE_PATTERNS:
        for fp in glob.glob(os.path.join(path, pattern)):
            name = os.path.basename(fp)
            if not name.startswith("~$"):  # Excel lock files
                names.add(name)
    return sorted(names)


def portfolio_id_from_filename(filename: str) -> str:
    """'0044733_03.12.2026.xlsx' -> '0044733'."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem.split("_", 1)[0]


def portfolio_label(filename: str) -> str:
    """'0044733_03.12.2026.xlsx' -> '0044733 (03.12.2026)'."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    pid, _, as_of = stem.partition("_")
    return f"{pid} ({as_of})" if as_of else pid


def portfolio_files_signature(portfolios=None, path=None) -> tuple:
    """(name, mtime, size) per selected file; used to invalidate cached positions."""
    path = path or default_portfolios_dir()
    names = list_portfolio_files(path) if portfolios is None else list(portfolios)
    sig = []
    for name in sorted(names):
        fp = os.path.join(path, name)
        try:
            st_ = os.stat(fp)
            sig.append((name, st_.st_mtime_ns, st_.st_size))
        except OSError:
            sig.append((name, None, None))
    return tuple(sig)


def read_bank_portfolio_xlsx(fp: str) -> pd.DataFrame:
    """
    Parse a bank portfolio export (French headers) and return equity positions only.

    The export is hierarchical: an asset-class header row has its label in the
    'ISIN' column, a category header row has its label in 'Nom du titre'; both
    have no currency. Position rows follow their headers. Only positions under
    EQUITY_CATEGORIES are returned, mapped to the column names used by the app.
    """
    raw = pd.read_excel(fp, sheet_name=0)
    cols = {_normalize_label(c): c for c in raw.columns}

    def _col(*candidates, prefix=False):
        for cand in candidates:
            key = _normalize_label(cand)
            if key in cols:
                return cols[key]
            if prefix:
                for norm, orig in cols.items():
                    if norm.startswith(key):
                        return orig
        return None

    isin_col = _col("ISIN")
    name_col = _col("Nom du titre")
    ccy_col = _col("Monnaie")
    if isin_col is None or name_col is None or ccy_col is None:
        raise ValueError(f"{os.path.basename(fp)}: missing ISIN / Nom du titre / Monnaie columns")

    mv_ref_col = _col("Montant (référence)", prefix=True)
    if mv_ref_col is not None and not str(mv_ref_col).strip().upper().endswith("CHF"):
        print(f"Warning: {os.path.basename(fp)} reference currency column is '{mv_ref_col}', not CHF.")

    asset_class = category = None
    records = []
    for _, row in raw.iterrows():
        isin, name, ccy = row[isin_col], row[name_col], row[ccy_col]
        if pd.isna(ccy):
            if pd.notna(isin):
                asset_class, category = str(isin).strip(), None
            elif pd.notna(name):
                category = str(name).strip()
            continue
        if category is None or _normalize_label(category) not in _EQUITY_CATEGORY_KEYS:
            continue
        records.append((asset_class, category, row))

    out_cols = [
        "Ticker", "ISIN / IBAN", "Description", "Position currency", "Qty", "Quantity",
        "Market price", "Price factor", "Market value (local)", "Market value in CHF",
        "Asset class", "Category", "Sector", "Region", "Country", "Issuer", "Portfolio",
    ]
    if not records:
        return pd.DataFrame(columns=out_cols)

    optional = {
        "Market price": _col("Prix du marché"),
        "Market value (local)": _col("Montant"),
        "Market value in CHF": mv_ref_col,
        "Sector": _col("Secteur"),
        "Region": _col("Région"),
        "Country": _col("Pays"),
        "Issuer": _col("Émetteur"),
    }
    qty_col = _col("Quantité")
    portfolio_id = portfolio_id_from_filename(fp)

    rows = []
    for asset_class, category, row in records:
        isin = row[isin_col]
        identifier = str(isin).strip() if pd.notna(isin) else str(row[name_col]).strip()
        qty = pd.to_numeric(row[qty_col], errors="coerce") if qty_col is not None else np.nan
        rec = {
            "Ticker": identifier,
            "ISIN / IBAN": identifier,
            "Description": row[name_col],
            "Position currency": str(row[ccy_col]).strip().upper(),
            "Qty": qty,
            "Quantity": qty,
            "Price factor": 0.01 if _normalize_label(category) in _PERCENT_QUOTED_KEYS else 1.0,
            # Remove listed option overlays through remove_equity_put_options().
            "Asset class": "Equities",
            "Category": category,
            "Portfolio": portfolio_id,
        }
        for out_name, src in optional.items():
            rec[out_name] = row[src] if src is not None else np.nan
        for num in ("Market price", "Market value (local)", "Market value in CHF"):
            rec[num] = pd.to_numeric(rec[num], errors="coerce")
        rows.append(rec)

    return pd.DataFrame(rows, columns=out_cols)


def _read_portfolio_csv(fp: str, sep=";", encoding="utf-8-sig") -> pd.DataFrame:
    """Legacy English CSV export, restricted to the equity asset class."""
    df = pd.read_csv(fp, sep=sep, encoding=encoding)
    if "Asset class" in df.columns:
        df = df[df["Asset class"].astype(str).str.strip().eq("Equities")].copy()
    df["Portfolio"] = portfolio_id_from_filename(fp)
    return df


def concatenate_portfolio_csvs(path=None, sep=";", encoding="utf-8-sig", lookthrough_enabled=False, portfolios=None):
    """
    Read the selected uploaded portfolios (bank xlsx exports and legacy CSVs),
    keep equity positions only, normalize identifiers to Bloomberg tickers,
    save ETF tickers, and optionally expand ETF look-through holdings.

    ``portfolios``: iterable of file names in ``path`` to include; ``None`` means
    every file. Positions in the same security are summed across portfolios.

    Fixes:
    - Groups once before ISIN resolution to collapse exact raw duplicates.
    - Resolves ISINs to full Bloomberg tickers.
    - Groups again after resolution, so IE00B5BMR087 and CSPX LN Equity collapse.
    - Saves etf_tickers.csv using canonical tickers, not '/isin/...' labels.
    """

    HOLDINGS_XLSM_NAME = "etf_full_holdings.xlsm"
    HOLDINGS_SHEET = "ALL_HOLDINGS"

    etf_dir = default_etf_dir()

    if path is None:
        path = default_portfolios_dir()

    def _clean_ticker_col(df):
        df = df.copy()
        df["Ticker"] = (
            df["Ticker"]
            .astype(str)
            .str.strip()
            .replace({"": np.nan, "?": np.nan, "nan": np.nan, "None": np.nan})
        )
        df = df.dropna(subset=["Ticker"])
        return df

    def _aggregate_by_ticker(df):
        """
        Aggregate rows by Ticker.
        Numeric columns are summed. Non-numeric columns keep the first non-null value.
        """
        if df.empty or "Ticker" not in df.columns:
            return df

        df = _clean_ticker_col(df)

        agg_map = {}
        for col in df.columns:
            if col == "Ticker":
                continue

            if col == "Portfolio":
                agg_map[col] = lambda s: ", ".join(sorted({str(v) for v in s.dropna()}))
                continue
            if col in NON_ADDITIVE_COLUMNS:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                agg_map[col] = "first"
                continue

            numeric_candidate = pd.to_numeric(df[col], errors="coerce")
            if numeric_candidate.notna().sum() > 0 and numeric_candidate.notna().sum() >= df[col].notna().sum() * 0.8:
                df[col] = numeric_candidate
                agg_map[col] = "sum"
            elif pd.api.types.is_numeric_dtype(df[col]):
                agg_map[col] = "sum"
            else:
                agg_map[col] = "first"

        if not agg_map:
            return df[["Ticker"]].drop_duplicates()

        return df.groupby("Ticker", as_index=False).agg(agg_map)

    if portfolios is None:
        selected_files = list_portfolio_files(path)
    else:
        available = set(list_portfolio_files(path))
        selected_files = [name for name in portfolios if name in available]
        missing = [name for name in portfolios if name not in available]
        if missing:
            print(f"Warning: selected portfolio files not found: {missing}")

    dfs = []
    for name in selected_files:
        fp = os.path.join(path, name)
        try:
            if name.lower().endswith(".xlsx"):
                df = read_bank_portfolio_xlsx(fp)
            else:
                df = _read_portfolio_csv(fp, sep=sep, encoding=encoding)
            if not df.empty:
                dfs.append(df)
        except Exception as e:
            print(f"Warning: failed to read '{fp}': {e}")

    if not dfs:
        return pd.DataFrame()

    df_final = pd.concat(dfs, ignore_index=True)

    if "Ticker" not in df_final.columns:
        if "ISIN / IBAN" in df_final.columns:
            df_final.rename(columns={"ISIN / IBAN": "Ticker"}, inplace=True)
        else:
            print("Warning: no 'Ticker' or 'ISIN / IBAN' column found in portfolio CSVs.")
            return pd.DataFrame()

    # Rows without an ISIN/IBAN (e.g. a Fixed Advance loan row) would otherwise be
    # dropped by _clean_ticker_col below; fall back to Description so they survive.
    if "Description" in df_final.columns:
        ticker_str = df_final["Ticker"].astype(str).str.strip()
        missing_ticker = df_final["Ticker"].isna() | ticker_str.isin(["", "nan", "None", "?"])
        df_final.loc[missing_ticker, "Ticker"] = df_final.loc[missing_ticker, "Description"]

    print(f"columns: {df_final.columns.tolist()}")

    df_final = _clean_ticker_col(df_final)

    # First aggregation: exact raw duplicates only.
    df_final = _aggregate_by_ticker(df_final)

    # Resolve ISINs to full Bloomberg tickers.
    try:
        base_ids = df_final["Ticker"].astype(str).str.strip().tolist()
        resolved_full = get_full_bbg_tickers_from_isins(base_ids) if base_ids else []

        print(f"Resolved full tickers: {resolved_full}")

        if resolved_full:
            df_final["Ticker"] = resolved_full
            df_final = _clean_ticker_col(df_final)

            # Key fix: second aggregation after resolution.
            df_final = _aggregate_by_ticker(df_final)

    except Exception as e:
        print(f"Warning: failed to resolve tickers from identifiers: {e}")

    # ETF detection + save etf_tickers.csv.
    df_etf = None

    try:
        sec_list = df_final["Ticker"].astype(str).str.strip().tolist()

        df_etf = get_fund_type(sec_list)
        # An unavailable lookup (no Bloomberg, nothing stored) must not erase the saved ETF list.
        lookup_ok = "FUND_TYP" in df_etf.columns and df_etf["FUND_TYP"].notna().any()
        df_etf = df_etf[df_etf["FUND_TYP"] == "ETF"].copy()

        if not df_etf.empty:
            df_etf["Ticker"] = df_etf["Ticker"].astype(str).str.strip()

            # Defensive cleanup: do not save unresolved Bloomberg ISIN labels.
            df_etf = df_etf[~df_etf["Ticker"].str.match(r"(?i)^/?isin/")].copy()
            df_etf = df_etf.drop_duplicates(subset=["Ticker"], keep="first")

        if lookup_ok:
            os.makedirs(etf_dir, exist_ok=True)
            etf_fp = os.path.join(etf_dir, "etf_tickers.csv")
            df_etf.to_csv(etf_fp, index=False, sep=";")
            print(f"Saved ETF tickers to: {etf_fp}")
        else:
            print("Fund types unavailable; keeping the existing etf_tickers.csv.")
        print(df_etf)

    except Exception as e:
        print(f"Warning: failed to save etf file: {e}")
        df_etf = None

    # Lookthrough expansion.
    if lookthrough_enabled:
        holdings_fp = os.path.join(etf_dir, HOLDINGS_XLSM_NAME)

        try:
            h = pd.read_excel(holdings_fp, sheet_name=HOLDINGS_SHEET, engine="openpyxl")
        except Exception as e:
            print(f"Warning: lookthrough enabled but failed to read holdings file '{holdings_fp}': {e}")
            return df_final

        h = h.rename(columns={c: c.strip() for c in h.columns})

        required = {"ETF", "Member", "Weight"}
        if not required.issubset(set(h.columns)):
            print(f"Warning: holdings sheet missing required columns {required}. Found: {list(h.columns)}")
            return df_final

        h["ETF"] = h["ETF"].astype(str).str.strip()
        h["Member"] = h["Member"].astype(str).str.strip()
        h["Weight"] = pd.to_numeric(h["Weight"], errors="coerce")
        h = h.dropna(subset=["ETF", "Member", "Weight"])

        # Determine which portfolio positions are ETFs directly from the
        # pre-prepared holdings file. This makes lookthrough independent of a
        # live Bloomberg FUND_TYP lookup (get_fund_type), which can be empty
        # when running off a Bloomberg terminal.
        df_final["Ticker"] = df_final["Ticker"].astype(str).str.strip()
        etfs_in_port = set(h["ETF"].unique()).intersection(set(df_final["Ticker"]))

        h = h[h["ETF"].isin(etfs_in_port)].copy()

        if h.empty:
            print("Warning: lookthrough enabled but no matching ETFs found in ALL_HOLDINGS.")
            return df_final

        # Normalize member weights so each ETF's constituents sum to 1.0. This
        # conserves the ETF position's market value during expansion and is
        # robust to how the source weights are scaled (percentages, fractions,
        # or partially normalized such as summing to 0.25 per ETF).
        etf_weight_sum = h.groupby("ETF")["Weight"].transform("sum")
        h["w_frac"] = np.where(etf_weight_sum != 0, h["Weight"] / etf_weight_sum, 0.0)

        etf_mask = df_final["Ticker"].isin(etfs_in_port)

        df_non_etf = df_final.loc[~etf_mask].copy()
        df_etf_rows = df_final.loc[etf_mask].copy()

        if df_etf_rows.empty:
            return df_final

        numeric_cols = [
            c for c in df_final.select_dtypes(include="number").columns
            if c not in NON_ADDITIVE_COLUMNS
        ]

        expanded_parts = []
        holdings_by_etf = {k: v for k, v in h.groupby("ETF")}

        for _, row in df_etf_rows.iterrows():
            etf_tkr = row["Ticker"]

            if etf_tkr not in holdings_by_etf:
                expanded_parts.append(pd.DataFrame([row]))
                continue

            members = holdings_by_etf[etf_tkr].copy()
            expanded = pd.DataFrame(index=members.index)

            for col in df_final.columns:
                expanded[col] = row[col]

            expanded["Ticker"] = members["Member"].values

            for col in numeric_cols:
                expanded[col] = pd.to_numeric(row[col], errors="coerce") * members["w_frac"].values

            expanded["Lookthrough_ETF"] = etf_tkr
            expanded["Lookthrough_Weight"] = members["w_frac"].values
            if "Market price" in expanded.columns:
                expanded["Market price"] = np.nan
            expanded_parts.append(expanded)

        if not expanded_parts:
            return df_final

        df_expanded_etfs = pd.concat(expanded_parts, ignore_index=True)
        df_final = pd.concat([df_non_etf, df_expanded_etfs], ignore_index=True)

        # Final aggregation in case multiple ETFs or direct holdings produce the same constituent.
        df_final = _aggregate_by_ticker(df_final)

    return df_final


def assign_ticker_for_short_term_investments(df: pd.DataFrame) -> pd.DataFrame:
    """
    For rows where Asset class == 'Short-term investments', set the Bloomberg-style ticker
    in the 'ISIN / IBAN' column based on the Position currency.

    Spec per requirement:
    - Position currency 'USD' => 'USDCHF Curncy'

    Any rows with other Position currency values are left unchanged (minimal spec).

    Returns the modified DataFrame (a shallow copy is not made; operates in place and returns df).
    """
    required_cols = ['Asset class', 'Position currency', 'Ticker']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"assign_ticker_for_short_term_investments: missing columns {missing}; no changes applied.")
        return df

    mask_sti = df['Asset class'].astype(str).str.strip().eq('Short-term investments')

    # Minimal mapping based on the requirement. Extend if needed.
    mapping = {
        'USD': 'USDCHF Curncy',
        'CHF': 'CHFCHF Curncy',
        'EUR': 'EURCHF Curncy',
    }

    # Apply only for rows matching the asset class and where we have a mapping
    pos_ccy = df.loc[mask_sti, 'Position currency'].astype(str).str.strip()
    new_tickers = pos_ccy.map(mapping)

    # Only update rows where a new ticker is defined (e.g., USD)
    update_mask = mask_sti.copy()
    update_mask.loc[mask_sti] = new_tickers.notna().values

    df.loc[update_mask, 'ISIN / IBAN'] = new_tickers.loc[update_mask]
    return df


def remove_equity_put_options(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove option overlay lines that have asset class 'Equities' and look like:
    'Put SPDR S&P500 Uts 16.January 2026 USD 410' or
    'Put Ste Strt SPDR TU 15.January 2027 USD 500'

    We detect these by filtering rows where:
    - Asset class == 'Equities'
    - Description starts with 'Put ' or 'Call ' (any listed option overlay)

    Returns a filtered DataFrame with the offending rows removed.
    """
    cols_needed = ['Asset class', 'Description']
    missing = [c for c in cols_needed if c not in df.columns]
    if missing:
        print(f"remove_equity_put_options: missing columns {missing}; no changes applied.")
        return df

    is_equity = df['Asset class'].astype(str).str.strip().eq('Equities')
    desc = df['Description'].astype(str).str.strip()

    looks_like_put = desc.str.match(r'(?i)^(?:Put|Call)\s', na=False)

    to_remove = is_equity & looks_like_put
    if to_remove.any():
        return df.loc[~to_remove].reset_index(drop=True)
    return df


def remove_fixed_advance_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows whose Description looks like a Fixed Advance deposit, e.g.:
    'Fixed Advance CHF, 0.81%, 09.04.2025-09.04.2026 (3275804)'

    Logic:
    - Check the 'Description' column and drop rows starting with 'Fixed Advance' (case-insensitive, ignores leading spaces).
    - If the Description column is missing, no changes are applied.

    Returns a filtered DataFrame.
    """
    if 'Description' not in df.columns:
        print("remove_fixed_advance_rows: missing column 'Description'; no changes applied.")
        return df

    desc = df['Description'].astype(str).str.strip()
    # Case-insensitive startswith check for 'Fixed Advance'
    mask_fixed_advance = desc.str.lower().str.startswith('fixed advance')

    if mask_fixed_advance.any():
        return df.loc[~mask_fixed_advance].reset_index(drop=True)
    return df

def _install_data_seam():
    """Route the Bloomberg reference helpers through ``refdata`` (live: record, stored: serve)."""
    from . import refdata

    module = globals()
    for name in refdata.ROUTED:
        module[name] = refdata.route(name, module[name])


_install_data_seam()
