* definisci i gruppi di paesi
local group1 "AT BE BG CH CY CZ DE DK EE EL ES FI FR HR HU"
local group2 "IE IS IT LT LU LV MT NL NO PL PT RO SE SI SK"

* costruisci la lista di variabili per il primo gruppo
local vars1
foreach c of local group1 {
    local vars1 `vars1' ratio_`c'
}

* costruisci la lista di variabili per il secondo gruppo
local vars2
foreach c of local group2 {
    local vars2 `vars2' ratio_`c'
}

display "`vars1'"
display "`vars2'"


local group1 "AT BE BG CH CY CZ DE DK EE EL ES FI FR HR HU"

gen byte group1 = 0
foreach c of local group1 {
    quietly replace group1 = 1 if CNTR_ID == "`c'"
}


twoway line ratio time if group1==1, ///
    legend(off) ///
    ytitle("ratio") xtitle("time") ///
    graphregion(color(white)) plotregion(color(white))
