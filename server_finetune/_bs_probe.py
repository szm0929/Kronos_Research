import baostock as bs
import pandas as pd

bs.login()
F = "date,time,code,open,high,low,close,volume,amount"

def first_rows(code, start, end):
    rs = bs.query_history_k_data_plus(code, F, start_date=start, end_date=end, frequency="5", adjustflag="3")
    rows = []
    while (rs.error_code == "0") & rs.next():
        rows.append(rs.get_row_data())
    n = len(rows)
    print(f"[{code} 5min {start}->{end}] rows={n}" + (f" first={rows[0][0]} {rows[0][1][8:12]}" if n else ""))

for y in ["2015", "2016", "2018", "2020", "2021", "2022"]:
    first_rows("sh.600000", f"{y}-01-05", f"{y}-01-09")
# 指数(行业指数也许可用做对照)
rs = bs.query_history_k_data_plus("sh.000300", F, start_date="2018-01-02", end_date="2018-01-05", frequency="5", adjustflag="3")
rows = []
while (rs.error_code == "0") & rs.next():
    rows.append(rs.get_row_data())
print(f"[index sh.000300 5min 2018] rows={len(rows)}")
bs.logout()
