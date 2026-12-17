twoway ///
    (rarea u1_all d1_all Years, ///
        fcolor(gs10) fintensity(none) lcolor(gs0) lwidth(none) lpattern(solid)) ///
    (line b_all Years, ///
        lcolor(blue) lwidth(medthick) msymbol(none) connect(direct)) ///
    (line bl_AT Years, lcolor(red)           lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_BE Years, lcolor(green)         lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_BG Years, lcolor(orange)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_CH Years, lcolor(purple)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_CY Years, lcolor(teal)          lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_CZ Years, lcolor(brown)         lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_DE Years, lcolor(cranberry)     lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_DK Years, lcolor(forest_green)  lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_EE Years, lcolor(gold)          lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_EL Years, lcolor(emidblue)      lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_ES Years, lcolor(dkorange)      lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_FI Years, lcolor(navy)          lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_FR Years, lcolor(maroon)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_HR Years, lcolor(eltgreen)      lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
    (line bl_HU Years, lcolor(ebblue)        lpattern(dash) msymbol(Oh) msize(vsmall) connect(direct)) ///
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
        order( ///
            2  "Baseline" ///
            3  "AT"  4  "BE"  5  "BG"  6  "CH"  7  "CY"  8  "CZ"  9  "DE" ///
            10 "DK" 11 "EE" 12 "EL" 13 "ES" 14 "FI" 15 "FR" 16 "HR" 17 "HU" ///
            18 "IE" 19 "IS" 20 "IT" 21 "LT" 22 "LU" 23 "LV" 24 "MT" ///
            25 "NL" 26 "NO" 27 "PL" 28 "PT" 29 "RO" 30 "SE" 31 "SI" 32 "SK" ///
        ) ///
        cols(4) pos(6) ring(1) region(lstyle(none)) size(small) ///
    ) ///
    xtitle("Year") ///
    title("Response of Prod to GC_Green", size(medium) color(black)) ///
   graphregion(color(white)) ///
    plotregion(color(white) )
graph combine "green_30.gph" "gdp_30.gph" "inv_30.gph" "emp_30.gph" "prod_30.gph" , plotregion(fcolor(white)) graphregion(fcolor(white))
graph export gdp_30.png , width(1500) height(1100) replace
