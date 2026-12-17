****
*per la winsorizzazione*
winsor2 wage, replace cuts(1 99)
**********
*
*consumi e investimenti green*
gen gov11_log=ln(env_investment_const_2015)
gen dgov11_log=d.gov11_log
gen peci1_log=ln(env_consumption_const_2015)
 gen dpeci1_log=d.peci1_log
 ***********
********

replace g_y= env_investment_const_2015/gdp_const_2015
replace aa= (dgov11_log) * (l.g_y)
*************
*******************
replace x=env_investment_const_2015/workers_thousands
replace x=x/100
replace aa= (dgov11_log) * (l.x)
***********************
***
replace g_y=env_investment_const_2015/gfcf_private_const_2015
replace aa= (dgov11_log) * (l.g_y)
************
replace aa=dgov11_log
************
*consumi*
**********

replace g_y= env_consumption_const_2015/gdp_const_2015
replace aa= (dpeci1_log) * (l.g_y)
**************
****************
replace x=env_consumption_const_2015/workers_thousands
replace x=x/100
replace aa= (dpeci1_log) * (l.x)
******************
***
replace g_y=env_consumption_const_2015/gfcf_private_const_2015
replace aa= (dpeci1_log) * (l.g_y)
**********
replace aa=dpeci1_log
***************************************************
* 0. Pulizia variabili usate per le IRF
*******************************************************
cap drop Years Zero b_all u1_all d1_all u2_all d2_all bl_*

*******************************************************
* 1. Orizzonti e baseline (tutti i paesi)
*******************************************************
* Orizzonti 0–4: uso le prime 5 osservazioni come “contenitore”
gen Years = _n-1 if _n <= 5
gen Zero  = 0     if _n <= 5

* Serie baseline (tutti i paesi)
gen b_all  = .
gen u1_all = .
gen d1_all = .
gen u2_all = .
gen d2_all = .

quietly forvalues h = 0/4 {

*xtscc cinv_log`h' aa l.dgov1_log  l.dpeci_log l.dprod_log  l.dinv_log l.dgov1_log  l.long_int i.time  , fe lag(5)                                                                                     
xtscc cprod_log`h' aa l.dgov11_log l.dprod_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int  i.time  , fe lag(5)                                                                                     

    replace b_all  = _b[aa]             if _n == `h' + 1
    replace u1_all = _b[aa] + 1 * _se[aa] if _n == `h' + 1
    replace d1_all = _b[aa] - 1 * _se[aa] if _n == `h' + 1
    replace u2_all = _b[aa] + 2 * _se[aa] if _n == `h' + 1
    replace d2_all = _b[aa] - 2 * _se[aa] if _n == `h' + 1
}
*******************************************************
* 2. Leave-one-out: IRF escludendo un paese alla volta
*******************************************************
* Lista di paesi presenti nel dataset
levelsof geo, local(countries)

foreach c of local countries {
    di "Estimating leave-one-out for `c'..."
    gen bl_`c' = .

    quietly forvalues h = 0/4 {
    xtscc cprod_log`h' aa l.dgov11_log  l.dprod_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int  i.time   ///
            if geo != "`c'", fe lag(5)

        replace bl_`c' = _b[aa] if _n == `h' + 1
    }
}

*******************************************************
* 3. Definizione gruppi di paesi (15 + 15)
*******************************************************
local group1 "AT BE BG CH CY CZ DE DK EE EL ES FI FR HR HU"
local group2 "IE IS IT LT LU LV MT NL NO PL PT RO SE SI SK"




* Group 1
label var bl_AT "AT"
label var bl_BE "BE"
label var bl_BG "BG"
label var bl_CH "CH"
label var bl_CY "CY"
label var bl_CZ "CZ"
label var bl_DE "DE"
label var bl_DK "DK"
label var bl_EE "EE"
label var bl_EL "EL"
label var bl_ES "ES"
label var bl_FI "FI"
label var bl_FR "FR"
label var bl_HR "HR"
label var bl_HU "HU"

* Group 2
label var bl_IE "IE"
label var bl_IS "IS"
label var bl_IT "IT"
label var bl_LT "LT"
label var bl_LU "LU"
label var bl_LV "LV"
label var bl_MT "MT"
label var bl_NL "NL"
label var bl_NO "NO"
label var bl_PL "PL"
label var bl_PT "PT"
label var bl_RO "RO"
label var bl_SE "SE"
label var bl_SI "SI"
label var bl_SK "SK"

***********
twoway ///
    (rarea u1_all d1_all Years, ///
        fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
    (line b_all Years, ///
        lcolor(blue) lwidth(medthick) msymbol(none) connect(direct)) ///
    (line bl_AT Years, lcolor(red)           lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_BE Years, lcolor(green)         lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_BG Years, lcolor(orange)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_CH Years, lcolor(purple)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_CY Years, lcolor(teal)          lpattern(dash) msymbol(Oh) msize (small) connect(direct)) ///
    (line bl_CZ Years, lcolor(brown)         lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_DE Years, lcolor(cranberry)     lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_DK Years, lcolor(forest_green)  lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_EE Years, lcolor(gold)          lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_EL Years, lcolor(emidblue)      lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_ES Years, lcolor(dkorange)      lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_FI Years, lcolor(navy)          lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_FR Years, lcolor(maroon)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_HR Years, lcolor(eltgreen)      lpattern(dash) msymbol(Oh)  msize(vsmall) connect(direct)) ///
    (line bl_HU Years, lcolor(ebblue)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line Zero Years, ///
        lcolor(black) lpattern(shortdash) msymbol(none) connect(direct)), ///
    legend( ///
        order(2 "Baseline" ///
              3 "AT" 4 "BE" 5 "BG" 6 "CH" 7 "CY" 8 "CZ" 9 "DE" ///
              10 "DK" 11 "EE" 12 "EL" 13 "ES" 14 "FI" 15 "FR" 16 "HR" 17 "HU") ///
          cols(4) pos(6) ring(1) region(lstyle(none)) size(small) ///
    ) ///
    graphregion(color(white)) ///
    plotregion(color(white) )
**************
twoway ///
    (rarea u1_all d1_all Years, ///
        fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
    (line b_all Years, ///
        lcolor(blue) lwidth(medthick) msymbol(none) connect(direct)) ///
    (line bl_IE Years, lcolor(red)           lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_IS Years, lcolor(green)         lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_IT Years, lcolor(orange)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_LT Years, lcolor(purple)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_LU Years, lcolor(teal)          lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_LV Years, lcolor(brown)         lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_MT Years, lcolor(cranberry)     lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_NL Years, lcolor(forest_green)  lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_NO Years, lcolor(gold)          lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_PL Years, lcolor(emidblue)      lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_PT Years, lcolor(dkorange)      lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_RO Years, lcolor(navy)          lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_SE Years, lcolor(maroon)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_SI Years, lcolor(eltgreen)      lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_SK Years, lcolor(ebblue)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line Zero Years, ///
        lcolor(black) lpattern(shortdash) msymbol(none) connect(direct)), ///
    legend( ///
        order(2 "Baseline" ///
              3 "IE" 4 "IS" 5 "IT" 6 "LT" 7 "LU" 8 "LV" 9 "MT" ///
              10 "NL" 11 "NO" 12 "PL" 13 "PT" 14 "RO" 15 "SE" 16 "SI" 17 "SK") ///
        cols(4) pos(6) ring(1) region(lstyle(none)) size(small) ///
    ) ///
    graphregion(color(white)) ///
    plotregion(color(white) )
*************************
*****************


