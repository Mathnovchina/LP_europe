*import excel "/Users/giovannaciaffi/Dropbox/green/eurostat_green_panel_converted.xlsx", sheet("Sheet1") firstrow
import excel "/Users/giovannaciaffi/Dropbox/green/eurostat_green_panel_full.xlsx", sheet("Sheet1") firstrow

drop AK AL
br long_rate_filled_estonia_full long_rate_filled geo time
rename long_rate_filled_estonia_full long_int

encode geo, generate(cou)
 tsset cou time
**********
drop if geo=="UK"
******
gen peci= public_consumption_const_2015+gfcf_public_const_2015
gen green= env_investment_const_2015+ env_consumption_const_2015
gen totemp_log=ln(workers_thousands)
gen hour_log=ln(hours_worked_thousands)
gen gdp_log=ln(gdp_const_2015)
gen gov1_log=ln(green)
gen peci_log= ln(peci)
gen prod_log=ln(value_added_per_1000_workers)
************
gen dgov1_log=d.gov1_log
gen dpeci_log=d.peci_log
gen dgdp_log=d.gdp_log
gen dtotemp_log= d.totemp_log
gen dhour_log=d.hour_log

gen inv= gfcf_private_const_2015
gen inv_log=ln(inv)
gen dinv_log=d.inv_log
gen dprod_log=d.prod_log
**************

**********

gen g_y=green/gdp_const_2015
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
cap drop Y1
gen Y1=b
**********
gen a=dgov1_log

**********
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



*moltiplicatori
drop G1
gen G1=b

*drop sum_Y1
gen sum_Y1 = sum(Y1)
 *sommiamo i beta dell'equazione della spesa
 *drop sum_G1
gen sum_G1 = sum(G1)
replace sum_Y1=0 if Y1==0
replace sum_G1=0 if G1==0
**********
 br sum_Y1 Y1 sum_G1 G1 
*take the ratio
drop ratio
gen ratio = sum_Y1 / sum_G1
rename ratio GDPmultiplier

br sum_Y2 Y2 sum_G1 G1 GDPmultiplier
export excel GDPmultiplier using "outputgdp.xlsx", firstrow(variables) replace

**************************
gen x=green/workers_thousands
replace x=x/100
replace aa= (dgov1_log) * (l.x)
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


cap drop Y2
gen Y2=b

cap drop sum_Y2
gen sum_Y2 = sum(Y2)
 *sommiamo i beta dell'equazione della spesa
 drop sum_G1
gen sum_G1 = sum(G1)
replace sum_Y2=0 if Y2==0
replace sum_G1=0 if G1==0
**********
 br sum_Y2 Y2 sum_G1 G1 
*take the ratio
*drop ratio
gen empmultiplier = sum_Y2 / sum_G1
br sum_Y2 Y2 sum_G1 G1 empmultiplier


export excel empmultiplier using "outputemp.xlsx", firstrow(variables) replace
 
******
replace g_y=green/gfcf_private_const_2015
replace aa= (dgov1_log) * (l.g_y)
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

**********

cap drop Y3
gen Y3=b

cap drop sum_Y3
gen sum_Y3 = sum(Y3)
 *sommiamo i beta dell'equazione della spesa
 drop sum_G1
gen sum_G1 = sum(G1)
replace sum_Y3=0 if Y3==0
replace sum_G1=0 if G1==0
**********
 br sum_Y3 Y3 sum_G1 G1 
*take the ratio
gen Invnetmultiplier = sum_Y3 / sum_G1
br sum_Y3 Y3 sum_G1 G1 Invnetmultiplier


export excel Invnetmultiplier using "outputinvnet.xlsx", firstrow(variables) replace
 

***************
replace a=dgov1_log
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
***********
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
gen Y4=b


gen sum_Y4 = sum(Y4)
replace sum_Y4=0 if Y4==0

**********
 br sum_Y4 Y4 sum_G1 G1 
*take the ratio
gen prodelasticity = sum_Y4 / sum_G1

br sum_Y4 Y4 sum_G1 G1 prodelasticity

 
export excel prodelasticity using "outputprod.xlsx", firstrow(variables) replace

 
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
replace aa=dgov1_log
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
xtscc cprod_log`h' aa l.dgov1_log l.dgdp_log  l.dprod_log l.dpeci_log  l.dhour_log l.long_int i.time  , fe lag(5)                                                                                     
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
