***********************
* PREPARA IL CONTENITORE
***********************
cap drop Years Zero b_sl u_sl d_sl b_ns u_ns d_ns Fdiff_sl Fdiff_ns
gen Years = _n-1 if _n<=5
gen Zero  = 0    if _n<=5

gen b_sl = .
gen u_sl = .
gen d_sl = .

gen b_ns = .
gen u_ns = .
gen d_ns = .

gen Fdiff_sl = .
gen Fdiff_ns = .

***********************
* LOOP PER SLACK + NON-SLACK
***********************
forvalues i = 0/5 {

    ******************************
    * 1) SHOCK SLACK = slgov 
    ******************************
    xi: ivreg2 f`i'cumuly ///
        (g`i'cumulg = slgov) ///
        sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci sl1int nsl1int ///
        nsl1lrgdp sl1lrgdp i.time i.cou, dkraay(`i') ///
        partial(sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci ///
                nsl1lrgdp sl1lrgdp sl1int nsl1int i.time i.cou)

    local Fsl = e(widstat)
    quietly replace Fdiff_sl = `Fsl' - 23.1085 if Years==`i'

    quietly replace b_sl = _b[g`i'cumulg]                       if Years==`i'
    quietly replace u_sl = _b[g`i'cumulg] + _se[g`i'cumulg]     if Years==`i'
    quietly replace d_sl = _b[g`i'cumulg] - _se[g`i'cumulg]     if Years==`i'


    ******************************
    * 2) SHOCK NON-SLACK = nslgov
    ******************************
    xi: ivreg2 f`i'cumuly ///
        (g`i'cumulg_ns = nslgov) ///
        sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci sl1int nsl1int ///
        nsl1lrgdp sl1lrgdp i.time i.cou, dkraay(`i') ///
        partial(sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci ///
                nsl1lrgdp sl1lrgdp sl1int nsl1int i.time i.cou)

    local Fns = e(widstat)
    quietly replace Fdiff_ns = `Fns' - 23.1085 if Years==`i'

    quietly replace b_ns = _b[g`i'cumulg_ns]                        if Years==`i'
    quietly replace u_ns = _b[g`i'cumulg_ns] + _se[g`i'cumulg_ns]    if Years==`i'
    quietly replace d_ns = _b[g`i'cumulg_ns] - _se[g`i'cumulg_ns]    if Years==`i'
}
********
*The lines show the difference between the effective F -statistic
*and the relevant threshold for the 5 percent level and are capped at 30
************
********
***
replace Fdiff_sl = 60 if Fdiff_sl > 60 & Fdiff_sl < .
replace Fdiff_ns = 60 if Fdiff_ns > 60 & Fdiff_ns < .

twoway ///
 (connected Fdiff_sl Years, msymbol(o)  lcolor(blue)) ///
 (connected Fdiff_ns Years, msymbol(+)  lcolor(red) lpattern(dash)) ///
 (line Zero Years, lcolor(black) lpattern(solid)), ///
 xtitle("h") ytitle("Effective F - 23.1") ///
 legend(order(1 "Low-income shock" 2 "High-income shock"))
