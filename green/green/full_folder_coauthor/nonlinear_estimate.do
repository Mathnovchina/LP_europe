
replace g_y=env__consu/ths_wpeople
replace dgov_log=  (a) * (l.g_y)
replace dgov_log=dgov_log/100


replace slgov = dgov_log*slack
replace nslgov = dgov_log
*********



xi: xtscc cgdp_log`h'  nslgov slgov 
sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int i.time, fe lag(1) 



******************
gen g_y=env__inv/deflated_GDP
gen dgov_log= (a) * (l.g_y)
******

gen slgov = dgov_log*slack1
gen nslgov = dgov_log*(1-slack1)
************

foreach var in 1 {
  
  gen sl`var'lrgdp = slack1*L`var'.dgdp_log
  gen sl`var'lrgov = slack1*L`var'.dgov1_log
  gen sl`var'lrgov1 = slack1*L`var'.dgov11_log
gen sl`var'lrpeci1 = slack1*L`var'.dpeci1_log
   *gen sl`var'lrbus = slack1*L`var'.dbusiness_log
   gen sl`var'lrpeci = slack1*L`var'.dpeci_log
  gen sl`var'lremp= slack1*L`var'.dtotemp
gen sl`var'int= slack1*L`var'.long_int
  *gen sl`var'lrlf= slack1*L`var'.dfl_log
*gen sl`var'shock1= slack1*L`var'.shock1
}
foreach var in 1 {
  
  gen sl`var'lrinv = slack1*L`var'.dinv_log
}
foreach var in 1 {
  
  gen sl`var'lprod = slack1*L`var'.dprod_log
}

foreach var in 1 {
  gen nsl`var'lrgdp = L`var'.dgdp_log
  gen nsl`var'lrgov = L`var'.dgov1_log
  gen nsl`var'lrgov1 = L`var'.dgov11_log
gen nsl`var'lrpeci1 = L`var'.dpeci1_log
   *gen nsl`var'lrbus = (1-slack1)*L`var'.dbusiness_log
   gen nsl`var'lrpeci = L`var'.dpeci_log
  gen nsl`var'lremp= L`var'.dtotemp
gen nsl`var'int= L`var'.long_int
  *gen nsl`var'lrlf= (1-slack1)*L`var'.dfl_log
*gen nsl`var'shock1= (1-slack1)*L`var'.shock1
}

foreach var in 1 {
  gen nsl`var'lrinv = L`var'.dinv_log
}
foreach var in 1 {
  gen nsl`var'lprod = L`var'.dprod_log
}
