

replace g_y=green/gdp_const_2015
replace dgov_log= (dgov1_log) * (l.g_y)
***********************

replace slgov = dgov_log*slack
replace nslgov = dgov_log*(1-slack)
************

foreach var in 1 {
  
  gen sl`var'lrgdp = slack*L`var'.dgdp_log
  gen sl`var'lrgov = slack*L`var'.dgov1_log
   *gen sl`var'lrbus = slack*L`var'.dbusiness_log
   gen sl`var'lrpeci = slack*L`var'.dpeci_log
  gen sl`var'lremp= slack*L`var'.dtotemp
gen sl`var'int= slack*L`var'.long_int
  *gen sl`var'lrlf= slack*L`var'.dfl_log
*gen sl`var'shock1= slack*L`var'.shock1
}
foreach var in 1 {
  
  gen sl`var'lrinv = slack*L`var'.dinv_log
}
foreach var in 1 {
  
  gen sl`var'lprod = slack*L`var'.dprod_log
}

foreach var in 1 {
  gen nsl`var'lrgdp = (1-slack)*L`var'.dgdp_log
  gen nsl`var'lrgov = (1-slack)*L`var'.dgov1_log
   *gen nsl`var'lrbus = (1-slack)*L`var'.dbusiness_log
   gen nsl`var'lrpeci = (1-slack)*L`var'.dpeci_log
  gen nsl`var'lremp= (1-slack)*L`var'.dtotemp
gen nsl`var'int= (1-slack)*L`var'.long_int
  *gen nsl`var'lrlf= (1-slack)*L`var'.dfl_log
*gen nsl`var'shock1= (1-slack)*L`var'.shock1
}

foreach var in 1 {
  gen nsl`var'lrinv = (1-slack)*L`var'.dinv_log
}
foreach var in 1 {
  gen nsl`var'lprod = (1-slack)*L`var'.dprod_log
}
**************
*****************
replace g_y=green/deflated_GDP
replace dgov_log= (dgov1_log) * (l.g_y)
******
replace dgov_log= (dgov1_log) * (l.g_y)


replace slgov = dgov_log*slack
replace  nslgov = dgov_log*(1-slack)
************
******
eststo clear
cap drop b b1 u d u1 d1 Years Zero
cap drop b u d Years Zero
*nsl1lrgov sl1lrgov nsl1lrpeci sl1lrpeci*

gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen b1=0
gen u=0
gen d=0
gen u1=0
gen d1=0
qui forv h = 0/4 {
*xi: xtscc cgdp_log`h'  nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int sl1lrbus nsl1lrbus i.time i.cou|time , fe lag(1)
*xi: xtscc cgdp_log`h'  nslgov slgov  nsl1shock1 sl1shock1 i.country_time, fe lag(1)
xi: xtscc cgdp_log`h'  nslgov slgov sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp  sl1int nsl1int i.time, fe lag(1) 
*nsl1lrbus sl1lrbus
*xi: xtscc cbusiness_log`h'  nslgov slgov sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp  sl1lrbus nsl1lrbus i.time, fe lag(1)   
*xi: xtscc  cconpriva_log`h'  nslgov slgov sl1lrpep  nsl1lrpep  sl1int nsl1int  sl1lrcon nsl1lrcon i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  cinvest_log`h'  nslgov slgov  sl1lrpep  nsl1lrpep sl1int nsl1int  sl1lrinv nsl1lrinv i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  i_rate3real`h'    nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int i.time, fe lag(1)                                                                                                                                                                    
                                                                                                                                                                
replace b = _b[nslgov]                     if _n == `h'+1
replace b1 = _b[slgov]                     if _n == `h'+1
replace u = _b[nslgov] + 1 * _se[nslgov]  if _n == `h'+1
replace d = _b[nslgov] - 1 * _se[nslgov]  if _n == `h'+1
replace u1 = _b[slgov] + 1 * _se[slgov]  if _n == `h'+1
replace d1 = _b[slgov] - 1 * _se[slgov]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle/non_linear"
***************
nois esttab , se nocons  star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep (nslgov)
nois esttab , se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov)
*****************
esttab  using s.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov) replace	
esttab  using ns.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(nslgov) replace
**************************

twoway ///
   (rarea u d Years, fcolor(ltblue ) fintensity(none) lcolor(white) lwidth(none) lpattern(solid)) ///
 (line b Years, lcolor(blue) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line b1 Years, lcolor(red) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line u1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)) ///
  (line d1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)), legend (off)  ///legend(order(2 3) label(2 "all others years") label(3 "GFC") )  ///
  // title(GDP (Y), size(medium) color(black)) /// 
    graphregion(color(white)) graphregion (ilwidth(thick))
  **********************************
twoway ///
   (rarea u d Years, fcolor(ltblue ) fintensity(none) lcolor(white) lwidth(none) lpattern(solid)) ///
   (line b Years, lcolor(blue) lwidth(medium) lpattern(solid) connect(direct)) ///
   (line b1 Years, lcolor(red) lwidth(medium) lpattern(solid) connect(direct)) ///
   (line u1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)) ///
   (line d1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)), legend(off) ///title(GDP (Y), size(medium) color(black)) /// 
   graphregion(color(white) ilwidth(thick))

***********************


cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "gdp.gph", replace
********
  ******
*******
replace slgov = dgov1_log*slack
replace nslgov = dgov1_log*(1-slack)
**********
**************
eststo clear
cap drop b b1 u d u1 d1 Years Zero
cap drop b u d Years Zero
*nsl1lrgov sl1lrgov nsl1lrpeci sl1lrpeci*

gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen b1=0
gen u=0
gen d=0
gen u1=0
gen d1=0
qui forv h = 0/4 {
*xi: xtscc cgdp_log`h'  nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int sl1lrbus nsl1lrbus i.time i.cou|time , fe lag(1)
*nsl1lrbus sl1lrbus
xi: xtscc cgov1_log`h'  nslgov slgov sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp sl1int nsl1int i.time, fe lag(1)   
*xi: xtscc  cconpriva_log`h'  nslgov slgov sl1lrpep  nsl1lrpep  sl1int nsl1int  sl1lrcon nsl1lrcon i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  cinvest_log`h'  nslgov slgov  sl1lrpep  nsl1lrpep sl1int nsl1int  sl1lrinv nsl1lrinv i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  i_rate3real`h'    nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int i.time, fe lag(1)                                                                                                                                                                    
                                                                                                                                                                
replace b = _b[nslgov]                     if _n == `h'+1
replace b1 = _b[slgov]                     if _n == `h'+1
replace u = _b[nslgov] + 1 * _se[nslgov]  if _n == `h'+1
replace d = _b[nslgov] - 1 * _se[nslgov]  if _n == `h'+1
replace u1 = _b[slgov] + 1 * _se[slgov]  if _n == `h'+1
replace d1 = _b[slgov] - 1 * _se[slgov]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle/non_linear"
***************
nois esttab , se nocons  star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep (nslgov)
nois esttab , se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov)
*****************
esttab  using s.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov) append	
esttab  using ns.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(nslgov) append
  **************

twoway ///
   (rarea u d Years, fcolor(ltblue ) fintensity(none) lcolor(white) lwidth(none) lpattern(solid)) ///
 (line b Years, lcolor(blue) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line b1 Years, lcolor(red) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line u1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)) ///
  (line d1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)), legend (off)  ///legend(order(2 3) label(2 "all others years") label(3 "GFC") )  ///
  title(Green Public Expenditure (G_Green), size(medium) color(black)) graphregion(color(white))
  **********************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "green.gph", replace
*****************
replace x=green/ths_wpeople
replace x=x/100
replace dgov_log= (shock_inter) * (x)
*****
replace slgov = dgov_log*slack
replace nslgov = dgov_log*(1-slack)
******
eststo clear
cap drop b b1 u d u1 d1 Years Zero
cap drop b u d Years Zero
*nsl1lrgov sl1lrgov nsl1lrpeci sl1lrpeci*

gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen b1=0
gen u=0
gen d=0
gen u1=0
gen d1=0
qui forv h = 0/4 {
*xi: xtscc cgdp_log`h'  nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int sl1lrbus nsl1lrbus i.time i.cou|time , fe lag(1)
*xi: xtscc cgdp_log`h'  nslgov slgov  nsl1shock1 sl1shock1 i.country_time, fe lag(1)
xi: xtscc ctotemp_log`h'  nslgov slgov sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci  nsl1lrgdp sl1lrgdp nsl1lremp sl1lremp sl1int nsl1int i.time, fe lag(1) 
*nsl1lrbus sl1lrbus
*xi: xtscc cbusiness_log`h'  nslgov slgov sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp  sl1lrbus nsl1lrbus i.time, fe lag(1)   
*xi: xtscc  cconpriva_log`h'  nslgov slgov sl1lrpep  nsl1lrpep  sl1int nsl1int  sl1lrcon nsl1lrcon i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  cinvest_log`h'  nslgov slgov  sl1lrpep  nsl1lrpep sl1int nsl1int  sl1lrinv nsl1lrinv i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  i_rate3real`h'    nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int i.time, fe lag(1)                                                                                                                                                                    
                                                                                                                                                                
replace b = _b[nslgov]                     if _n == `h'+1
replace b1 = _b[slgov]                     if _n == `h'+1
replace u = _b[nslgov] + 1 * _se[nslgov]  if _n == `h'+1
replace d = _b[nslgov] - 1 * _se[nslgov]  if _n == `h'+1
replace u1 = _b[slgov] + 1 * _se[slgov]  if _n == `h'+1
replace d1 = _b[slgov] - 1 * _se[slgov]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle/non_linear"
***************
nois esttab , se nocons  star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep (nslgov)
nois esttab , se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov)
*****************
esttab  using s1.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov) replace	
esttab  using ns1.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(nslgov) replace
**************************

twoway ///
   (rarea u d Years, fcolor(ltblue ) fintensity(none) lcolor(white) lwidth(none) lpattern(solid)) ///
 (line b Years, lcolor(blue) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line b1 Years, lcolor(red) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line u1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)) ///
  (line d1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)), legend (off)  ///legend(order(2 3) label(2 "all others years") label(3 "GFC") )  ///
  title(Total Employment (Emp), size(medium) color(black)) graphregion(color(white))
  **********************************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "emp.gph", replace
*******
**************
*****
replace g_y=green/inv
replace dgov_log= (shock_inter) * (l.g_y)

*****
replace slgov = dgov_log*slack
replace nslgov = dgov_log*(1-slack)
******
eststo clear
cap drop b b1 u d u1 d1 Years Zero
cap drop b u d Years Zero
*nsl1lrgov sl1lrgov nsl1lrpeci sl1lrpeci*

gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen b1=0
gen u=0
gen d=0
gen u1=0
gen d1=0
qui forv h = 0/4 {
*xi: xtscc cgdp_log`h'  nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int sl1lrbus nsl1lrbus i.time i.cou|time , fe lag(1)
*xi: xtscc cgdp_log`h'  nslgov slgov  nsl1shock1 sl1shock1 i.country_time, fe lag(1)
xi: xtscc cinv_log`h'  nslgov slgov sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp  nsl1lrinv sl1lrinv sl1int nsl1int i.time, fe lag(1) 
*nsl1lrbus sl1lrbus
*xi: xtscc cbusiness_log`h'  nslgov slgov sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp  sl1lrbus nsl1lrbus i.time, fe lag(1)   
*xi: xtscc  cconpriva_log`h'  nslgov slgov sl1lrpep  nsl1lrpep  sl1int nsl1int  sl1lrcon nsl1lrcon i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  cinvest_log`h'  nslgov slgov  sl1lrpep  nsl1lrpep sl1int nsl1int  sl1lrinv nsl1lrinv i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  i_rate3real`h'    nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int i.time, fe lag(1)                                                                                                                                                                    
                                                                                                                                                                
replace b = _b[nslgov]                     if _n == `h'+1
replace b1 = _b[slgov]                     if _n == `h'+1
replace u = _b[nslgov] + 1 * _se[nslgov]  if _n == `h'+1
replace d = _b[nslgov] - 1 * _se[nslgov]  if _n == `h'+1
replace u1 = _b[slgov] + 1 * _se[slgov]  if _n == `h'+1
replace d1 = _b[slgov] - 1 * _se[slgov]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle/non_linear"
***************
nois esttab , se nocons  star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep (nslgov)
nois esttab , se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov)
*****************
esttab  using s1.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov) append	
esttab  using ns1.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(nslgov) append
**************************

twoway ///
   (rarea u d Years, fcolor(ltblue ) fintensity(none) lcolor(white) lwidth(none) lpattern(solid)) ///
 (line b Years, lcolor(blue) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line b1 Years, lcolor(red) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line u1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)) ///
  (line d1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)), legend (off)  ///legend(order(2 3) label(2 "all others years") label(3 "GFC") )  ///
  title(Private Investment (Inv), size(medium) color(black)) graphregion(color(white))
  **********************************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "inv.gph", replace
********
*****
replace slgov = shock_inter *slack
replace nslgov = shock_inter *(1-slack)
**********
**************
eststo clear
cap drop b b1 u d u1 d1 Years Zero
cap drop b u d Years Zero
*nsl1lrgov sl1lrgov nsl1lrpeci sl1lrpeci*

gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen b1=0
gen u=0
gen d=0
gen u1=0
gen d1=0
qui forv h = 0/4 {
*xi: xtscc cgdp_log`h'  nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int sl1lrbus nsl1lrbus i.time i.cou|time , fe lag(1)
*nsl1lrbus sl1lrbus
xi: xtscc cprod_log`h'  nslgov slgov sl1lrgov nsl1lrgov nsl1lrgdp sl1lrgdp sl1lrpeci nsl1lrpeci nsl1lprod sl1lprod sl1int nsl1int i.time, fe lag(1)   
*xi: xtscc  cconpriva_log`h'  nslgov slgov sl1lrpep  nsl1lrpep  sl1int nsl1int  sl1lrcon nsl1lrcon i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  cinvest_log`h'  nslgov slgov  sl1lrpep  nsl1lrpep sl1int nsl1int  sl1lrinv nsl1lrinv i.cou|time i.time  , fe lag(1)                                                                                                                                                                    
*xi: xtscc  i_rate3real`h'    nslgov slgov sl1lrpep  nsl1lrpep nsl1lrgdp sl1lrgdp sl1int nsl1int i.time, fe lag(1)                                                                                                                                                                    
                                                                                                                                                                
replace b = _b[nslgov]                     if _n == `h'+1
replace b1 = _b[slgov]                     if _n == `h'+1
replace u = _b[nslgov] + 1 * _se[nslgov]  if _n == `h'+1
replace d = _b[nslgov] - 1 * _se[nslgov]  if _n == `h'+1
replace u1 = _b[slgov] + 1 * _se[slgov]  if _n == `h'+1
replace d1 = _b[slgov] - 1 * _se[slgov]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle/non_linear"
***************
nois esttab , se nocons  star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep (nslgov)
nois esttab , se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov)
*****************
esttab  using s2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(slgov) replace	
esttab  using ns2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(nslgov) replace
  **************

twoway ///
   (rarea u d Years, fcolor(ltblue ) fintensity(none) lcolor(white) lwidth(none) lpattern(solid)) ///
 (line b Years, lcolor(blue) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line b1 Years, lcolor(red) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line u1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)) ///
  (line d1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)), legend (off)  ///legend(order(2 3) label(2 "all others years") label(3 "GFC") )  ///
  title(Labour Productivity (Prod), size(medium) color(black)) graphregion(color(white))
  **********************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "prod.gph", replace
*****************
*****************
graph combine "green.gph" "gdp.gph" "inv.gph" "emp.gph" "prod.gph" , plotregion(fcolor(white)) graphregion(fcolor(white))
graph export figure_nonlinear1.png , width(1500) height(1100) replace
graph save "figure_nonlinear1.gph", replace
graph export figure_nonlinear1.eps
********

