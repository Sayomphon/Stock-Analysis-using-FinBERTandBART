# EDGAR fixture audit — Week 3 exit gate

Recorded 2026-08-24 from SEC EDGAR (public domain). For each
row, open the filing (accession link) and confirm the mapped value
against the statement for the stated period, then tick the box.
The exit gate needs all 10 instruments verified. If a mapped value
is not the headline figure (for example a revenue subtotal), fix
the concept order in `fetchers/financials.py::METRIC_CONCEPTS`,
re-record and re-audit.

| Ticker | Period | Metric | Value | Form | Accession | Verified |
|---|---|---|---|---|---|---|
| AAPL | FY2026-Q3 | cash | 39544000000 | 10-Q | [0000320193-26-000020](https://www.sec.gov/Archives/edgar/data/320193/000032019326000020/) | [ ] |
| AAPL | FY2026-Q3 | dividend | 0.27 | 10-Q | [0000320193-26-000020](https://www.sec.gov/Archives/edgar/data/320193/000032019326000020/) | [ ] |
| AAPL | FY2026-Q3 | eps | 2.02 | 10-Q | [0000320193-26-000020](https://www.sec.gov/Archives/edgar/data/320193/000032019326000020/) | [ ] |
| AAPL | FY2026-Q3 | net_income | 29789000000 | 10-Q | [0000320193-26-000020](https://www.sec.gov/Archives/edgar/data/320193/000032019326000020/) | [ ] |
| AAPL | FY2026-Q3 | operating_income | 35695000000 | 10-Q | [0000320193-26-000020](https://www.sec.gov/Archives/edgar/data/320193/000032019326000020/) | [ ] |
| AAPL | FY2026-Q3 | revenue | 109417000000 | 10-Q | [0000320193-26-000020](https://www.sec.gov/Archives/edgar/data/320193/000032019326000020/) | [ ] |
| MSFT | FY2026-Q3 | buyback | 4627000000 | 10-Q | [0001193125-26-191507](https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/) | [ ] |
| MSFT | FY2026-Q3 | capex | 30876000000 | 10-Q | [0001193125-26-191507](https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/) | [ ] |
| MSFT | FY2026-Q3 | cash | 32105000000 | 10-Q | [0001193125-26-191507](https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/) | [ ] |
| MSFT | FY2026-Q3 | dividend | 0.91 | 10-Q | [0001193125-26-191507](https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/) | [ ] |
| MSFT | FY2026-Q3 | eps | 4.27 | 10-Q | [0001193125-26-191507](https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/) | [ ] |
| MSFT | FY2026-Q3 | net_income | 31778000000 | 10-Q | [0001193125-26-191507](https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/) | [ ] |
| MSFT | FY2026-Q3 | operating_cash_flow | 46679000000 | 10-Q | [0001193125-26-191507](https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/) | [ ] |
| MSFT | FY2026-Q3 | operating_income | 38398000000 | 10-Q | [0001193125-26-191507](https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/) | [ ] |
| MSFT | FY2026-Q3 | revenue | 82886000000 | 10-Q | [0001193125-26-191507](https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/) | [ ] |
| NVDA | FY2027-Q1 | buyback | 19312000000 | 10-Q | [0001045810-26-000052](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000052/) | [ ] |
| NVDA | FY2027-Q1 | cash | 13237000000 | 10-Q | [0001045810-26-000052](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000052/) | [ ] |
| NVDA | FY2027-Q1 | dividend | 0.01 | 10-Q | [0001045810-26-000052](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000052/) | [ ] |
| NVDA | FY2027-Q1 | eps | 2.39 | 10-Q | [0001045810-26-000052](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000052/) | [ ] |
| NVDA | FY2027-Q1 | net_income | 58321000000 | 10-Q | [0001045810-26-000052](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000052/) | [ ] |
| NVDA | FY2027-Q1 | operating_cash_flow | 50344000000 | 10-Q | [0001045810-26-000052](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000052/) | [ ] |
| NVDA | FY2027-Q1 | operating_income | 53536000000 | 10-Q | [0001045810-26-000052](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000052/) | [ ] |
| NVDA | FY2027-Q1 | revenue | 81615000000 | 10-Q | [0001045810-26-000052](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000052/) | [ ] |
| AMZN | FY2026-Q2 | cash | 78213000000 | 10-Q | [0001018724-26-000026](https://www.sec.gov/Archives/edgar/data/1018724/000101872426000026/) | [ ] |
| AMZN | FY2026-Q2 | eps | 5.75 | 10-Q | [0001018724-26-000026](https://www.sec.gov/Archives/edgar/data/1018724/000101872426000026/) | [ ] |
| AMZN | FY2026-Q2 | net_income | 62647000000 | 10-Q | [0001018724-26-000026](https://www.sec.gov/Archives/edgar/data/1018724/000101872426000026/) | [ ] |
| AMZN | FY2026-Q2 | operating_cash_flow | 45387000000 | 10-Q | [0001018724-26-000026](https://www.sec.gov/Archives/edgar/data/1018724/000101872426000026/) | [ ] |
| AMZN | FY2026-Q2 | operating_income | 27461000000 | 10-Q | [0001018724-26-000026](https://www.sec.gov/Archives/edgar/data/1018724/000101872426000026/) | [ ] |
| AMZN | FY2026-Q2 | revenue | 200606000000 | 10-Q | [0001018724-26-000026](https://www.sec.gov/Archives/edgar/data/1018724/000101872426000026/) | [ ] |
| GOOGL | FY2026-Q2 | cash | 55911000000 | 10-Q | [0001652044-26-000071](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000071/) | [ ] |
| GOOGL | FY2026-Q2 | dividend | 0.22 | 10-Q | [0001652044-26-000071](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000071/) | [ ] |
| GOOGL | FY2026-Q2 | eps | 9.11 | 10-Q | [0001652044-26-000071](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000071/) | [ ] |
| GOOGL | FY2026-Q2 | net_income | 112193000000 | 10-Q | [0001652044-26-000071](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000071/) | [ ] |
| GOOGL | FY2026-Q2 | operating_income | 40770000000 | 10-Q | [0001652044-26-000071](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000071/) | [ ] |
| GOOGL | FY2026-Q2 | revenue | 119796000000 | 10-Q | [0001652044-26-000071](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000071/) | [ ] |
| META | FY2026-Q2 | cash | 15462000000 | 10-Q | [0001628280-26-050705](https://www.sec.gov/Archives/edgar/data/1326801/000162828026050705/) | [ ] |
| META | FY2026-Q2 | dividend | 0.525 | 10-Q | [0001628280-26-050705](https://www.sec.gov/Archives/edgar/data/1326801/000162828026050705/) | [ ] |
| META | FY2026-Q2 | eps | 6.18 | 10-Q | [0001628280-26-050705](https://www.sec.gov/Archives/edgar/data/1326801/000162828026050705/) | [ ] |
| META | FY2026-Q2 | net_income | 15848000000 | 10-Q | [0001628280-26-050705](https://www.sec.gov/Archives/edgar/data/1326801/000162828026050705/) | [ ] |
| META | FY2026-Q2 | operating_income | 18775000000 | 10-Q | [0001628280-26-050705](https://www.sec.gov/Archives/edgar/data/1326801/000162828026050705/) | [ ] |
| META | FY2026-Q2 | revenue | 60801000000 | 10-Q | [0001628280-26-050705](https://www.sec.gov/Archives/edgar/data/1326801/000162828026050705/) | [ ] |
| WMT | FY2027-Q1 | buyback | 2080000000 | 10-Q | [0000104169-26-000102](https://www.sec.gov/Archives/edgar/data/104169/000010416926000102/) | [ ] |
| WMT | FY2027-Q1 | capex | 6684000000 | 10-Q | [0000104169-26-000102](https://www.sec.gov/Archives/edgar/data/104169/000010416926000102/) | [ ] |
| WMT | FY2027-Q1 | cash | 10729000000 | 10-Q | [0000104169-26-000102](https://www.sec.gov/Archives/edgar/data/104169/000010416926000102/) | [ ] |
| WMT | FY2027-Q1 | dividend | 0.99 | 10-Q | [0000104169-26-000102](https://www.sec.gov/Archives/edgar/data/104169/000010416926000102/) | [ ] |
| WMT | FY2027-Q1 | eps | 0.67 | 10-Q | [0000104169-26-000102](https://www.sec.gov/Archives/edgar/data/104169/000010416926000102/) | [ ] |
| WMT | FY2027-Q1 | net_income | 5330000000 | 10-Q | [0000104169-26-000102](https://www.sec.gov/Archives/edgar/data/104169/000010416926000102/) | [ ] |
| WMT | FY2027-Q1 | operating_cash_flow | 4738000000 | 10-Q | [0000104169-26-000102](https://www.sec.gov/Archives/edgar/data/104169/000010416926000102/) | [ ] |
| WMT | FY2027-Q1 | operating_income | 7493000000 | 10-Q | [0000104169-26-000102](https://www.sec.gov/Archives/edgar/data/104169/000010416926000102/) | [ ] |
| WMT | FY2027-Q1 | revenue | 175684000000 | 10-Q | [0000104169-26-000102](https://www.sec.gov/Archives/edgar/data/104169/000010416926000102/) | [ ] |
| JPM | FY2026-Q2 | cash | 24720000000 | 10-Q | [0001628280-26-054343](https://www.sec.gov/Archives/edgar/data/19617/000162828026054343/) | [ ] |
| JPM | FY2026-Q2 | dividend | 1.5 | 10-Q | [0001628280-26-054343](https://www.sec.gov/Archives/edgar/data/19617/000162828026054343/) | [ ] |
| JPM | FY2026-Q2 | eps | 7.7 | 10-Q | [0001628280-26-054343](https://www.sec.gov/Archives/edgar/data/19617/000162828026054343/) | [ ] |
| JPM | FY2026-Q2 | net_income | 21155000000 | 10-Q | [0001628280-26-054343](https://www.sec.gov/Archives/edgar/data/19617/000162828026054343/) | [ ] |
| JPM | FY2026-Q2 | revenue | 57347000000 | 10-Q | [0001628280-26-054343](https://www.sec.gov/Archives/edgar/data/19617/000162828026054343/) | [ ] |
| JNJ | FY2026-Q2 | cash | 20422000000 | 10-Q | [0000200406-26-000153](https://www.sec.gov/Archives/edgar/data/200406/000020040626000153/) | [ ] |
| JNJ | FY2026-Q2 | eps | 2.27 | 10-Q | [0000200406-26-000153](https://www.sec.gov/Archives/edgar/data/200406/000020040626000153/) | [ ] |
| JNJ | FY2026-Q2 | net_income | 5534000000 | 10-Q | [0000200406-26-000153](https://www.sec.gov/Archives/edgar/data/200406/000020040626000153/) | [ ] |
| JNJ | FY2026-Q2 | revenue | 25310000000 | 10-Q | [0000200406-26-000153](https://www.sec.gov/Archives/edgar/data/200406/000020040626000153/) | [ ] |
| PG | FY2026-Q3 | dividend | 1.0568 | 10-Q | [0000080424-26-000060](https://www.sec.gov/Archives/edgar/data/80424/000008042426000060/) | [ ] |
| PG | FY2026-Q3 | eps | 1.63 | 10-Q | [0000080424-26-000060](https://www.sec.gov/Archives/edgar/data/80424/000008042426000060/) | [ ] |
| PG | FY2026-Q3 | net_income | 3932000000 | 10-Q | [0000080424-26-000060](https://www.sec.gov/Archives/edgar/data/80424/000008042426000060/) | [ ] |
| PG | FY2026-Q3 | operating_income | 4576000000 | 10-Q | [0000080424-26-000060](https://www.sec.gov/Archives/edgar/data/80424/000008042426000060/) | [ ] |
| PG | FY2026-Q3 | revenue | 21235000000 | 10-Q | [0000080424-26-000060](https://www.sec.gov/Archives/edgar/data/80424/000008042426000060/) | [ ] |
