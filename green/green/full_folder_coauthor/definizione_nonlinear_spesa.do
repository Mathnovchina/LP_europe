
gen prova= env__consu/green
gen prova1= env__total/peci
* Step 1: Calcola la mediana annuale di gen_prova
bys Year: egen median_prova = median(prova)
bys Year: egen median_prova1 = median(prova1)

bys Year: egen percentile75_prova = pctile(prova1), p(25)
* Step 2: Crea una variabile di classificazione basata sulla mediana annuale
gen classification = ""
replace classification = "Quota Alta" if prova >= median_prova
replace classification = "Quota Bassa" if prova < median_prova
***********************
generate slack1 = 0
replace slack1 = 1 if classification == "Quota Bassa"
************
gen classification1 = ""
replace classification1 = "Quota Alta" if prova1 >= percentile75_prova
replace classification1 = "Quota Bassa" if prova1 < percentile75_prova
***************
xi:xtscc cinv_log`h'  nslgov slgov sl1lrgov1 nsl1lrgov1 sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp sl1int nsl1int nsl1lrinv sl1lrinv i.time, fe lag(1) 
**************


* Calcolo della mediana annuale nel sample
bys time: egen median_gdp_pc = median(real_gdp_per_capita)

* Dummy low-income (sotto la mediana annuale)
gen D_LI = ( real_gdp_per_capita< median_gdp_pc)
***************
***************
 Calcolo della mediana annuale nel sample
bys time: egen median_gdp_pc1 = median(prova)

* Dummy low-income (sotto la mediana annuale)
gen D_LI1 = ( prova< median_gdp_pc1)
