
*linear**********
replace g_y=green/deflated_GDP
replace i_y=peci/deflated_GDP
replace aa= (a) * (l.g_y)
replace aa1= (a1)*(l.i_y)
**

gen g_y=green/deflated_GDP
gen aa= (a) * (l.g_y)
***************************



**************

gen g_y=green/deflated_GDP
gen aa= (dgov1_log) * (l.g_y)
*******************************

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
xtscc cgdp_log`h' aa l.dgov1_log l.dgdp_log  l.dpeci_log  l.long_int i.time  , fe lag(5)                                                                                     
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
 xtitle(Year) title(Response of Y to G_Green , size(medium) color(black)) graphregion(color(white))  ///
 graphregion (ilwidth(thick))
 *********************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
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
xtscc cgov1_log`h' a l.dgov1_log l.dgdp_log  l.dpeci_log  l.long_int i.time, fe lag(1)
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
 xtitle(Year) title(Response of G_Green to G_Green , size(medium) color(black)) graphregion(color(white))  ///
 graphregion (ilwidth(thick))
 *************************************************************************
 cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "green.gph", replace
*******
**************************
replace x=green/ths_wpeople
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
xtscc ctotemp_log`h' aa l.dgov1_log l.dgdp_log  l.dpeci_log  l.dtotemp_log l.long_int i.time  , fe lag(5)                                                                                     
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
 xtitle(Year) title(Response of Emp to G_Green , size(medium) color(black)) graphregion(color(white))  ///
 graphregion (ilwidth(thick))
*******************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "emp.gph", replace
*******
******
replace g_y=green/inv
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
xtscc cinv_log`h' aa l.dgov1_log l.dgdp_log  l.dpeci_log  l.dinv_log l.long_int i.time  , fe lag(5)                                                                                     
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
 xtitle(Year) title(Response of Inv to G_Green , size(medium) color(black)) graphregion(color(white))  ///
 graphregion (ilwidth(thick))
****************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "inv.gph", replace
***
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
xtscc cprod_log`h' a l.dgov1_log l.dgdp_log  l.dpeci_log l.dprod_log l.long_int i.time  , fe lag(1)                                                                                     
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
 xtitle(Year) title(Response of Prod to G_Green , size(medium) color(black)) graphregion(color(white))  ///
 graphregion (ilwidth(thick))
 ****************************
cd "/Users/giovannaciaffi/Dropbox/green/grafici"
graph save "prod.gph", replace
***
 *******
***********
graph combine "green.gph" "gdp.gph" "inv.gph" "emp.gph" "prod.gph" , plotregion(fcolor(white)) graphregion(fcolor(white))
graph export figure.png , width(1500) height(1100) replace
graph save "figure.gph", replace
*******
 *********************
*****************
replace x=green/ths__whoury
replace x=x/100
replace aa= (a) * (l.x)
******** 
 **************

eststo clear
cap drop b u1 d1 u2 d2  Years Zero
cap drop b u d Years Zero
gen Years = _n-1 if _n<=6
gen Zero =  0    if _n<=6
gen b=0
gen u1=0
gen d1=0
gen u2=0
gen d2=0

qui forv h = 0/5 {
xtscc chour_log`h' aa l.dgov1_log l.dgdp_log  l.dpeci_log  l.dhour_log l.long_int i.time  , fe lag(5)                                                                                     
*xtscc gdp_log`h' a l.gov1_log l.gdp_log  l.peci_log l.short_int  i.time  , fe lag(1)                                                                                     

replace b = _b[aa]                     if _n == `h'+1
replace u1 = _b[aa] + 1 * _se[aa]  if _n == `h'+1
replace d1 = _b[aa] - 1 * _se[aa]  if _n == `h'+1
replace u2 = _b[aa] + 2 * _se[aa]  if _n == `h'+1
replace d2 = _b[aa] - 2 * _se[aa]  if _n == `h'+1
eststo 
}
nois esttab , se nocons keep(aa)
esttab  using c2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(aa) replace
**
 twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 xtitle(Year) title(Response of Emp to G_Green , size(medium) color(black)) graphregion(color(white))  ///
 graphregion (ilwidth(thick))
******************
**********************

**
