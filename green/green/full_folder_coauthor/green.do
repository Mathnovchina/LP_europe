*stime ex ante Matthieu Bordenave*
import excel "/Users/giovannaciaffi/Downloads/RAW_DATA.xlsx", sheet("Sheet1") firstrow
*
*import excel "/Users/giovannaciaffi/Downloads/Copia di merged_data.xlsx", sheet("Sheet1") firstrow clear
 *import excel "/Users/giovannaciaffi/Downloads/Copia di merged_data.xlsx", sheet("Sheet1") firstrow clear
import excel "/Users/giovannaciaffi/Dropbox/green/dataset.xls", sheet("Sheet1") firstrow
encode CNTR_ID, generate(cou)
 tsset cou time
drop in 289
drop in 236/288
drop in 320/346
**********
**********
gen peci= final_cons+ gfcf_pub
gen green= env_consu+ env_inv
gen totemp_log=ln(ths_wpeople)
gen hour_log=ln(ths_whoury)
gen gdp_log=ln(deflated_GDP)
gen gov1_log=ln(green)
gen peci_log= ln(peci)
gen prod_log=ln(va_thwokers)
************
gen dgov1_log=d.gov1_log
gen dpeci_log=d.peci_log
gen dgdp_log=d.gdp_log
gen dtotemp_log= d.totemp_log
gen dhour_log=d.hour_log
gen inv= gfcf_-gfcf__pub
gen inv_log=ln(inv)
gen dinv_log=d.inv_log
gen dprod_log=d.prod_log
**************
foreach x in   gdp_log gov1_log peci_log totemp_log  prod_log inv_log hour_log {
forv h = 0/8 {
*gen c`x'`h' = (f`h'.`x '- l.`x')		// Use for cumulative IRF
gen `x'`h' = (f`h'.`x ')		// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}

**********************
foreach x in   gdp_log gov1_log peci_log totemp_log  prod_log inv_log hour_log {
forv h = 0/8 {
gen c`x'`h' = (f`h'.`x '- l.`x')		// Use for cumulative IRF
*gen `x'`h' = (f`h'.`x ')		// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
***************************

program linearregression
args loglikelihood betaxi sigmasquared
quietly replace `loglikelihood' = (-1/2)*ln(2*_pi) - (1/2)*ln(`sigmasquared')- (1/(2*`sigmasquared'))*($ML_y1-`betaxi')^2
end
**********************************************************************************
ml model lf linearregression (Betas: dgov1_log= l.dgov1_log l.dgdp_log l.dpeci_log l.long_int i.time i.cou) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a=dgov1_log-res
drop res
***********
ml model lf linearregression (Betas: dpeci_log=dgov1_log l.dgov1_log l.dgdp_log l.dpeci_log l.long_int  i.time i.cou ) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a1=dpeci_log-res
**************
****************************************************************************
ml model lf linearregression (Betas: gov1_log= l.gov1_log l.gdp_log l.peci_log i.time i.cou) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a=gov1_log-res
drop res
***********
ml model lf linearregression (Betas: peci_log=gov1_log l.gov1_log l.gdp_log l.peci_log  i.time i.cou ) (Variance:), vce(cluster cou)
ml maximize, difficult
predict res
gen a1=peci_log-res
**************
**********
replace g_y=green/deflated_GDP
replace i_y=peci/deflated_GDP
replace aa= (a) * (l.g_y)
replace aa1= (a1)*(l.i_y)
**
replace x=green/ths__whoury
replace x=x/100
********
replace g_y=green/inv
replace aa= (a) * (l.g_y)
***************************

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
xtscc cgdp_log`h' aa l.dgov1_log l.dgdp_log  l.dpeci_log  l.dhour_log  i.time  , fe lag(5)                                                                                     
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
 xtitle(Year) title(Response of Prod to G_Green , size(medium) color(black)) graphregion(color(white))  ///
 graphregion (ilwidth(thick))
 *********************
*****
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
xtscc cgdp_log`h' a l.dgov1_log l.dgdp_log  l.dpeci_log l.long_int  i.time, fe lag(1)
replace b = _b[a]                     if _n == `h'+1
replace u1 = _b[a] + 1 * _se[a]  if _n == `h'+1
replace d1 = _b[a] - 1 * _se[a]  if _n == `h'+1
replace u2 = _b[a] + 2 * _se[a]  if _n == `h'+1
replace d2 = _b[a] - 2 * _se[a]  if _n == `h'+1
eststo 
}

nois esttab , se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a) 
esttab  using c2.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a) append
twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 xtitle(Year) title(Response of G_Green to G_Green , size(medium) color(black)) graphregion(color(white))  ///
 graphregion (ilwidth(thick))
 *************************************************************************
 **************
 *********************PECI**************************
		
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
xtscc cpeci_log`h' a1 a l.dgov1_log l.dgdp_log l.dpeci_log l.short_int    i.time, fe lag(1)                                                                                        
replace b = _b[a1]                     if _n == `h'+1
replace u1 = _b[a1] + 1 * _se[a1]  if _n == `h'+1
replace d1 = _b[a1] - 1 * _se[a1]  if _n == `h'+1
replace u2 = _b[a1] + 2 * _se[a1]  if _n == `h'+1
replace d2 = _b[a1] - 2 * _se[a1]  if _n == `h'+1
eststo 
}
nois esttab , se nocons keep(a1)
esttab  using c1.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a1) replace
twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend(label(1 "confidence interval 95%") label(2 "confidence interval 68%")label(3 "b")) ///
 ytitle(Percent) xtitle(Year) title(Response of GDP to 1pp shock to G_CI, size(medium) color(black))
 *********************************
 *EX-POST*
 *LOG-LEVEL*
 ml model lf linearregression (Betas: gov1_log= l.gov1_log l.gdp_log l.peci_log  i.time i.cou ) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a=gov1_log-res
drop res
***********
ml model lf linearregression (Betas: peci_log=gov1_log l.gov1_log l.gdp_log l.peci_log  i.time i.cou ) (Variance:), vce(cluster cou)
ml maximize, difficult
predict res
gen a1=peci_log-res
**************
 ***********************************************************************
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
xtscc prod_log`h' a l.gov1_log l.gdp_log  l.prod_log l.peci_log   i.time  , fe lag(1)                                                                                     
replace b = _b[a]                     if _n == `h'+1
replace u1 = _b[a] + 1 * _se[a]  if _n == `h'+1
replace d1 = _b[a] - 1 * _se[a]  if _n == `h'+1
replace u2 = _b[a] + 2 * _se[a]  if _n == `h'+1
replace d2 = _b[a] - 2 * _se[a]  if _n == `h'+1
eststo 
}
nois esttab , se nocons keep(a)
esttab  using c.csv,  se nocons star(+ 0.32 * 0.1 ** 0.05 *** 0.01) keep(a) replace
twoway ///
 (rarea u2 d2 Years, fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
 (rarea u1 d1 Years, fcolor(gs14) lcolor(white)) (line b Years, lcolor(blue) lwidth(thick) lpattern(solid) connect(direct)) ///
 (line Zero Years, lcolor(black) lpattern(solid) connect(direct)), legend (off)  ///
 xtitle(Year) title(Response of Y to G_Green , size(medium) color(black)) graphregion(color(white))  ///
 graphregion (ilwidth(thick))
 ****************************
 *******
 
