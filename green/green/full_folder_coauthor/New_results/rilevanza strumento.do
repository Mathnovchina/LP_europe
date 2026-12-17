***********************
* PREPARA IL CONTENITORE
***********************
cap drop Years Zero b_sl u_sl d_sl b_ns u_ns d_ns Fdiff_sl Fdiff_ns F_sl F_ns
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

* nuove variabili per la F "piena"
gen F_sl = .
gen F_ns = .

***********************
* LOOP PER SLACK + NON-SLACK
***********************
forvalues i = 0/5 {

    ******************************
    * 1) SHOCK SLACK = slgov 
    ******************************
    xi: ivreg2 f`i'cumuly ///
        (g`i'cumulg = slgov) ///
        sl1lrgov1 nsl1lrgov1 sl1lrpeci1 nsl1lrpeci1 sl1int nsl1int ///
        nsl1lrgdp sl1lrgdp i.time i.cou, dkraay(`i') ///
        

    local Fsl = e(widstat)

    quietly replace F_sl     = `Fsl'              if Years==`i'
    quietly replace Fdiff_sl = `Fsl' - 23.1085    if Years==`i'

    quietly replace b_sl = _b[g`i'cumulg]                    if Years==`i'
    quietly replace u_sl = _b[g`i'cumulg] + _se[g`i'cumulg]  if Years==`i'
    quietly replace d_sl = _b[g`i'cumulg] - _se[g`i'cumulg]  if Years==`i'


    ******************************
    * 2) SHOCK NON-SLACK = nslgov
    ******************************
    xi: ivreg2 f`i'cumuly ///
        (g`i'cumulg_ns = nslgov) ///
        sl1lrgov1 nsl1lrgov1 sl1lrpeci1 nsl1lrpeci1 sl1int nsl1int ///
        nsl1lrgdp sl1lrgdp i.time i.cou, dkraay(`i') 
        

    local Fns = e(widstat)

    quietly replace F_ns      = `Fns'              if Years==`i'
    quietly replace Fdiff_ns  = `Fns' - 23.1085    if Years==`i'

    quietly replace b_ns = _b[g`i'cumulg_ns]                       if Years==`i'
    quietly replace u_ns = _b[g`i'cumulg_ns] + _se[g`i'cumulg_ns]  if Years==`i'
    quietly replace d_ns = _b[g`i'cumulg_ns] - _se[g`i'cumulg_ns]  if Years==`i'
}

