*consumi e investimenti green*
gen gov11_log=ln(env__inv)
gen dgov11_log=d.gov11_log
gen peci1_log=ln(env__consu)
 gen dpeci1_log=d.peci1_log
 ****************
********************
foreach x in  gov11_log peci1_log {
forv h = 0/8 {
gen c`x'`h' = (f`h'.`x '- l.`x')		// Use for cumulative IRF
*gen `x'`h' = (f`h'.`x ')		// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}

****************
ml model lf linearregression (Betas: dgov11_log= l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int i.time i.cou) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a=dgov11_log-res
drop res


*************
**

replace g_y= env__inv/deflated_GDP
gen aa= (a) * (l.g_y)

replace aa= (dgov11_log) * (l.g_y)
***************************

eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc cgdp_log`h' aa l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int  i.time  , fe lag(5)                                                                                     
*xtscc gdp_log`h' a l.gov1_log l.gdp_log  l.peci_log l.short_int  i.time  , fe lag(1)                                                                                     

replace b = _b[aa]                     if _n == `h'+1
replace u1 = _b[aa] + 1 * _se[aa]  if _n == `h'+1
replace d1 = _b[aa] - 1 * _se[aa]  if _n == `h'+1
replace u2 = _b[aa] + 2 * _se[aa]  if _n == `h'+1
replace d2 = _b[aa] - 2 * _se[aa]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"
nois esttab , se nocons keep(aa)
esttab  using i2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(aa) replace
**
 twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 /// xtitle(Year) title(GDP (Y), size(medium) color(black))  ///
graphregion(color(white)) graphregion (ilwidth(thick))
 ********************************************************************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "gdp.gph", replace
*************
graph export gdp.png , width(1500) height(1100) replace
graph export gdp2.eps, replace
graph save "gdp.gph", replace
*******
*************
*****
eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc cgov11_log`h' a l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int i.time, fe lag(1)
replace b = _b[a]                     if _n == `h'+1
replace u1 = _b[a] + 1 * _se[a]  if _n == `h'+1
replace d1 = _b[a] - 1 * _se[a]  if _n == `h'+1
replace u2 = _b[a] + 2 * _se[a]  if _n == `h'+1
replace d2 = _b[a] - 2 * _se[a]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"
nois esttab , se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a) 
esttab  using i2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a) append 

twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 /// xtitle(Year) title(Green Public Expenditure (G_Green), size(medium) color(black)) ///
 graphregion(color(white)) graphregion (ilwidth(thick))
 *************************************************************************
 cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "green.gph", replace
*******
graph export green_inv.png , width(1500) height(1100) replace
graph export green_inv.eps, replace
graph save "green_inv.gph", replace
******
**************************
replace x=env__inv/ths_wpeople
replace x=x/100
replace aa= (a) * (l.x)
***********************
replace aa= (dgov11_log) * (l.x)
 **************

eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc ctotemp_log`h' aa l.dgov11_log l.dgdp_log l.dpeci_log l.dtotemp_log l.dpeci1_log l.long_int i.time  , fe lag(5)                                                                                     
*xtscc gdp_log`h' a l.gov1_log l.gdp_log  l.peci_log l.short_int  i.time  , fe lag(1)                                                                                     

replace b = _b[aa]                     if _n == `h'+1
replace u1 = _b[aa] + 1 * _se[aa]  if _n == `h'+1
replace d1 = _b[aa] - 1 * _se[aa]  if _n == `h'+1
replace u2 = _b[aa] + 2 * _se[aa]  if _n == `h'+1
replace d2 = _b[aa] - 2 * _se[aa]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"

nois esttab , se nocons keep(aa)
esttab  using d2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(aa) replace
**
 twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 /// xtitle(Year) title(Total Employment (Emp), size(medium) color(black)) ///
graphregion(color(white)) graphregion (ilwidth(thick))
 *************************************************************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "emp.gph", replace
*******
**
graph export empl.png , width(1500) height(1100) replace
graph export empl.eps, replace
graph save "empl.gph", replace
******
******
replace g_y=env__inv/inv
replace aa= (a) * (l.g_y)
***************************

replace aa= (dgov11_log) * (l.g_y)
******** 
 **************

eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc cinv_log`h' aa l.dgov11_log l.dgdp_log  l.dinv_log l.dpeci_log l.dpeci1_log l.long_int i.time  , fe lag(5)                                                                                     
*xtscc gdp_log`h' a l.gov1_log l.gdp_log  l.peci_log l.short_int  i.time  , fe lag(1)                                                                                     

replace b = _b[aa]                     if _n == `h'+1
replace u1 = _b[aa] + 1 * _se[aa]  if _n == `h'+1
replace d1 = _b[aa] - 1 * _se[aa]  if _n == `h'+1
replace u2 = _b[aa] + 2 * _se[aa]  if _n == `h'+1
replace d2 = _b[aa] - 2 * _se[aa]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"
nois esttab , se nocons keep(aa)
esttab  using d2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(aa) append
**
 twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 /// xtitle(Year) title(Private Investment (Inv), size(medium) color(black)) ///
graphregion(color(white)) graphregion (ilwidth(thick))
 *************************************************************************
****************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "inv.gph", replace
***
*******
**
graph export inv.png , width(1500) height(1100) replace
graph export inv.eps, replace
graph save "inv.gph", replace
******
***********************************************************************
eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc cprod_log`h' a l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.dprod_log l.long_int i.time  , fe lag(1)                                                                                     
replace b = _b[a]                     if _n == `h'+1
replace u1 = _b[a] + 1 * _se[a]  if _n == `h'+1
replace d1 = _b[a] - 1 * _se[a]  if _n == `h'+1
replace u2 = _b[a] + 2 * _se[a]  if _n == `h'+1
replace d2 = _b[a] - 2 * _se[a]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"
nois esttab , se nocons keep(a)
esttab  using c.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a) replace
twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 /// xtitle(Year) title(Labour Productivity (Prod), size(medium) color(black))  ///
graphregion(color(white)) graphregion (ilwidth(thick))
 ********************************************************************************
**
 ****************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "prod.gph", replace
***
graph export prod.png , width(1500) height(1100) replace
graph export prod.eps, replace
graph save "prod.gph", replace
******
 *******
***********
graph combine "green.gph" "gdp.gph" "inv.gph" "emp.gph" "prod.gph" , plotregion(fcolor(white)) graphregion(fcolor(white))
graph export figure2.png , width(1500) height(1100) replace
graph export figure2.eps, replace
graph save "figure2.gph", replace
*******
*****
************consumi***********
****************
ml model lf linearregression (Betas: dpeci1_log= l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int i.time i.cou) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a=dpeci1_log-res
drop res


*************
**

replace g_y= env__consu/deflated_GDP
replace aa= (a) * (l.g_y)
***************************

eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc cgdp_log`h' aa l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int  i.time  , fe lag(5)                                                                                     
*xtscc gdp_log`h' a l.gov1_log l.gdp_log  l.peci_log l.short_int  i.time  , fe lag(1)                                                                                     

replace b = _b[aa]                     if _n == `h'+1
replace u1 = _b[aa] + 1 * _se[aa]  if _n == `h'+1
replace d1 = _b[aa] - 1 * _se[aa]  if _n == `h'+1
replace u2 = _b[aa] + 2 * _se[aa]  if _n == `h'+1
replace d2 = _b[aa] - 2 * _se[aa]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"
nois esttab , se nocons keep(aa)
esttab  using c2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(aa) replace
**
 twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 /// xtitle(Year) title(GDP (Y), size(medium) color(black)) ///
graphregion(color(white)) graphregion (ilwidth(thick))
 *********************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "gdp.gph", replace
*************
graph export gdp.png , width(1500) height(1100) replace
graph export gdp2.eps, replace
graph save "gdp.gph", replace
*************
*****
eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc cpeci1_log`h' a l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int i.time, fe lag(1)
replace b = _b[a]                     if _n == `h'+1
replace u1 = _b[a] + 1 * _se[a]  if _n == `h'+1
replace d1 = _b[a] - 1 * _se[a]  if _n == `h'+1
replace u2 = _b[a] + 2 * _se[a]  if _n == `h'+1
replace d2 = _b[a] - 2 * _se[a]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"
nois esttab , se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a) 
esttab  using c2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a) append
twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 ///xtitle(Year) title(Green Public Expenditure (G_Green), size(medium) color(black)) ///
graphregion(color(white)) graphregion (ilwidth(thick))
 *************************************************************************
 cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "green.gph", replace
*******
graph export green_con.png , width(1500) height(1100) replace
graph export green_con.eps, replace
graph save "green_con.gph", replace
******
**************************
replace x=env__consu/ths_wpeople
replace x=x/100
replace aa= (a) * (l.x)
***********************
 **************

eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc ctotemp_log`h' aa l.dgov11_log l.dgdp_log l.dpeci_log l.dtotemp_log l.dpeci1_log l.long_int i.time  , fe lag(5)                                                                                     
*xtscc gdp_log`h' a l.gov1_log l.gdp_log  l.peci_log l.short_int  i.time  , fe lag(1)                                                                                     

replace b = _b[aa]                     if _n == `h'+1
replace u1 = _b[aa] + 1 * _se[aa]  if _n == `h'+1
replace d1 = _b[aa] - 1 * _se[aa]  if _n == `h'+1
replace u2 = _b[aa] + 2 * _se[aa]  if _n == `h'+1
replace d2 = _b[aa] - 2 * _se[aa]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"

nois esttab , se nocons keep(aa)
esttab  using d2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(aa) replace
**
 twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 /// xtitle(Year) title(Total Employment (Emp), size(medium) color(black)) ///
graphregion(color(white)) graphregion (ilwidth(thick))
 *************************************************************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "emp.gph", replace
*******
**
graph export empl.png , width(1500) height(1100) replace
graph export empl.eps, replace
graph save "empl.gph", replace
******
******
replace g_y=env__consu/inv
replace aa= (a) * (l.g_y)
***************************
******** 
 **************

eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc cinv_log`h' aa l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.dinv_log l.long_int i.time  , fe lag(5)                                                                                     
*xtscc gdp_log`h' a l.gov1_log l.gdp_log  l.peci_log l.short_int  i.time  , fe lag(1)                                                                                     

replace b = _b[aa]                     if _n == `h'+1
replace u1 = _b[aa] + 1 * _se[aa]  if _n == `h'+1
replace d1 = _b[aa] - 1 * _se[aa]  if _n == `h'+1
replace u2 = _b[aa] + 2 * _se[aa]  if _n == `h'+1
replace d2 = _b[aa] - 2 * _se[aa]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"
nois esttab , se nocons keep(aa)
esttab  using d2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(aa) append
**
 twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)   ///
 /// xtitle(Year) title(Private Investment (Inv), size(medium) color(black)) ///
graphregion(color(white)) graphregion (ilwidth(thick))
 *************************************************************************
****************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "inv.gph", replace
***
*******
**
graph export inv.png , width(1500) height(1100) replace
graph export inv.eps, replace
graph save "inv.gph", replace
******
***********************************************************************
eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/4 {
xtscc cprod_log`h' a l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.dprod_log l.long_int i.time  , fe lag(1)                                                                                     
replace b = _b[a]                     if _n == `h'+1
replace u1 = _b[a] + 1 * _se[a]  if _n == `h'+1
replace d1 = _b[a] - 1 * _se[a]  if _n == `h'+1
replace u2 = _b[a] + 2 * _se[a]  if _n == `h'+1
replace d2 = _b[a] - 2 * _se[a]  if _n == `h'+1
eststo 
}
cd "/Users/giovannaciaffi/Dropbox/green/tabelle"
nois esttab , se nocons keep(a)
esttab  using c.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a) replace
twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)   ///
 /// xtitle(Year) title(Labour Productivity (Prod), size(medium) color(black))  ///
graphregion(color(white)) graphregion (ilwidth(thick))
 ********************************************************************************
**
 ****************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "prod.gph", replace
***
graph export prod.png , width(1500) height(1100) replace
graph export prod.eps, replace
graph save "prod.gph", replace
******
***********
graph combine "green.gph" "gdp.gph" "inv.gph" "emp.gph" "prod.gph" , plotregion(fcolor(white)) graphregion(fcolor(white))
graph export figure3.png , width(1500) height(1100) replace
graph export figure3.eps, replace
graph save "figure3.gph", replace
*****
****************
ml model lf linearregression (Betas: dgov11_log= l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int i.time i.cou) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a=dgov11_log-res
drop res

**************proviamo non linearità con cons e inv**********************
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
  gen nsl`var'lrgdp = (1-slack1)*L`var'.dgdp_log
  gen nsl`var'lrgov = (1-slack1)*L`var'.dgov1_log
  gen nsl`var'lrgov1 = (1-slack1)*L`var'.dgov11_log
gen nsl`var'lrpeci1 = (1-slack1) *L`var'.dpeci1_log
   *gen nsl`var'lrbus = (1-slack1)*L`var'.dbusiness_log
   gen nsl`var'lrpeci = (1-slack1)*L`var'.dpeci_log
  gen nsl`var'lremp= (1-slack1)*L`var'.dtotemp
gen nsl`var'int= (1-slack1)*L`var'.long_int
  *gen nsl`var'lrlf= (1-slack1)*L`var'.dfl_log
*gen nsl`var'shock1= (1-slack1)*L`var'.shock1
}

foreach var in 1 {
  gen nsl`var'lrinv = (1-slack1)*L`var'.dinv_log
}
foreach var in 1 {
  gen nsl`var'lprod = (1-slack1)*L`var'.dprod_log
}
**************
*****************
replace g_y=env__inv/deflated_GDP
replace dgov_log= (a) * (g_y)
******

replace slgov = dgov_log*slack1
replace  nslgov = dgov_log*(1-slack1)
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
xi: xtscc cgdp_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int i.time, fe lag(1) 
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
  title(Response of Y to GI_Green, size(medium) color(black)) graphregion(color(white))
  **********************************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "gdp.gph", replace
********
  ******
*******
replace slgov = a*slack1
replace nslgov = a*(1-slack1)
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
xi: xtscc cgov11_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int i.time, fe lag(1)   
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
  title(Response of GI_Green to GI_Green, size(medium) color(black)) graphregion(color(white))
  **********************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "green.gph", replace
*****************
replace x=env__inv/ths_wpeople
replace x=x/100
replace dgov_log= (a) * (x)
*****
replace slgov = dgov_log*slack1
replace nslgov = dgov_log*(1-slack1)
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
xi: xtscc ctotemp_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int nsl1lremp sl1lremp sl1int nsl1int i.time, fe lag(1) 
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
  title(Response of Emp to GI_Green, size(medium) color(black)) graphregion(color(white))
  **********************************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "emp.gph", replace
*******
**************
*****
replace g_y=env__inv/inv
replace dgov_log= (a) * (g_y)

*****
replace slgov = dgov_log*slack1
replace nslgov = dgov_log*(1-slack1)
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
xi: xtscc cinv_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1xi:xtscc cinv_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp sl1int nsl1int nsl1lrinv sl1lrinv i.time, fe lag(1) 
*xi:xtscc cinv_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp sl1int nsl1int nsl1lrinv sl1lrinv i.time, fe lag(1) 

*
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
  title(Response of Inv to GI_Green, size(medium) color(black)) graphregion(color(white))
  **********************************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "inv.gph", replace
********
*****
replace slgov = a*slack1
replace nslgov = a*(1-slack1)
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
xi: xtscc cprod_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int nsl1lprod sl1lprod sl1int nsl1int i.time, fe lag(1)   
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
  title(Response of Prod to GI_Green, size(medium) color(black)) graphregion(color(white))
  **********************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "prod.gph", replace
*****************
*****************
graph combine "green.gph" "gdp.gph" "inv.gph" "emp.gph" "prod.gph" , plotregion(fcolor(white)) graphregion(fcolor(white))
graph export figure_nonlinear.png , width(1500) height(1100) replace
graph export figure_nonlinear.eps
graph save "figure_nonlinear.gph", replace
********
***************
*consumi*
**************
ml model lf linearregression (Betas: dpeci1_log= l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int i.time i.cou) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a=dpeci1_log-res
drop res
*****************
gen g_y=env__consu/deflated_GDP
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
  gen nsl`var'lrgdp = (1-slack1)*L`var'.dgdp_log
  gen nsl`var'lrgov = (1-slack1)*L`var'.dgov1_log
  gen nsl`var'lrgov1 = (1-slack1)*L`var'.dgov11_log
gen nsl`var'lrpeci1 = (1-slack1) *L`var'.dpeci1_log
   *gen nsl`var'lrbus = (1-slack1)*L`var'.dbusiness_log
   gen nsl`var'lrpeci = (1-slack1)*L`var'.dpeci_log
  gen nsl`var'lremp= (1-slack1)*L`var'.dtotemp
gen nsl`var'int= (1-slack1)*L`var'.long_int
  *gen nsl`var'lrlf= (1-slack1)*L`var'.dfl_log
*gen nsl`var'shock1= (1-slack1)*L`var'.shock1
}

foreach var in 1 {
  gen nsl`var'lrinv = (1-slack1)*L`var'.dinv_log
}
foreach var in 1 {
  gen nsl`var'lprod = (1-slack1)*L`var'.dprod_log
}
**************
*****************
replace g_y=env__consu/deflated_GDP
replace dgov_log= (a) * (g_y)
******

replace slgov = dgov_log*slack1
replace  nslgov = dgov_log*(1-slack1)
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
xi: xtscc cgdp_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int i.time, fe lag(1) 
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
  title(Response of Y to GC_Green, size(medium) color(black)) graphregion(color(white))
  **********************************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "gdp.gph", replace
********
  ******
*******
replace slgov = a*slack1
replace nslgov = a*(1-slack1)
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
xi: xtscc cpeci1_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int i.time, fe lag(1)   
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
  title(Response of GC_Green to GC_Green, size(medium) color(black)) graphregion(color(white))
  **********************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "green.gph", replace
*****************
replace x=env__consu/ths_wpeople
replace x=x/100
replace dgov_log= (a) * (x)
*****
replace slgov = dgov_log*slack1
replace nslgov = dgov_log*(1-slack1)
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
xi: xtscc ctotemp_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int nsl1lremp sl1lremp sl1int nsl1int i.time, fe lag(1) 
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
  title(Response of Emp to GC_Green, size(medium) color(black)) graphregion(color(white))
  **********************************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "emp.gph", replace
*******
**************
*****
replace g_y=env__consu/inv
replace dgov_log= (a) * (g_y)

*****
replace slgov = dgov_log*slack1
replace nslgov = dgov_log*(1-slack1)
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
xi: xtscc cinv_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int  nsl1lrinv sl1lrinv sl1int nsl1int i.time, fe lag(1) 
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
  title(Response of Inv to GC_Green, size(medium) color(black)) graphregion(color(white))
  **********************************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "inv.gph", replace
********
*****
replace slgov = a*slack1
replace nslgov = a*(1-slack1)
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
xi: xtscc cprod_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int nsl1lprod sl1lprod sl1int nsl1int i.time, fe lag(1)   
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
  title(Response of Prod to GC_Green, size(medium) color(black)) graphregion(color(white))
  **********************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "prod.gph", replace
*****************
*****************
graph combine "green.gph" "gdp.gph" "inv.gph" "emp.gph" "prod.gph" , plotregion(fcolor(white)) graphregion(fcolor(white))
graph export figure_nonlinear.png , width(1500) height(1100) replace
graph save "figure_nonlinear.gph", replace
********
