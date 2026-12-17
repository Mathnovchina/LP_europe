use "/Users/giovannaciaffi/Dropbox/green/CNTR_RG_20M_2024_3035/CNTR_data_merged.dta"
rename CNTR_ID geo
merge 1:m geo using  "/Users/giovannaciaffi/Dropbox/green/CNTR_RG_20M_2024_3035/dataset_new_mappe.dta"
keep if _merge==3
sort geo
replace time = 2000 in 6
replace time = 2000 in 43
replace time = 2000 in 706
replace time = 2000 in 703
******************
Calcolo della mediana annuale nel sample
bys time: egen median_gdp_pc = median(real_gdp_per_capita)

* Dummy low-income (sotto la mediana annuale)
gen D_LI = ( real_gdp_per_capita< median_gdp_pc)
***************
gen slack= D_LI
replace slack=. if geo=="UK"
*********
*mappa slack*
capture restore
preserve
keep if time==2000

grmap slack using CNTR_coords3_prova.dta, id(_ID) t(2000) ///
    clmethod(custom) clb(0 0.5 1.5) ///
    fcolor(ltblue navy) ///
    ndfcolor(white) ///
    ocolor(black ..) osize(thin ..) ///
    graphregion(color(white)) ///
    legend(order(2 "High income" 3 "Low income" 1 "No data") cols(1) size(small))

restore




***************
*share*

gen share1=env_total_const_2015/(population/1000000)
replace share=. if geo=="UK"


bysort cou: egen mean_share1 = mean(share1)




gen share2=env_total_const_2015/gdp_const_2015
replace share=. if geo=="UK"


bysort cou: egen mean_share2 = mean(share2)





gen share3=env_total_const_2015/peci
replace share=. if geo=="UK"


bysort cou: egen mean_share3 = mean(share3)

***************
**************
**************
*mappe*
capture restore
preserve
keep if time==2000


grmap mean_share1 using CNTR_coords3_prova.dta, id(_ID) t(2000) ///
    clmethod(quantile) cln(4) ///
    fcolor("230 245 230" "179 225 179" "102 194 102" "35 139 69") ///
    ndfcolor(white) ///
    ocolor(black ..) osize(thin ..) ///
    graphregion(color(white)) ///
    legend(cols(1) size(small))
restore

*************

capture restore
preserve
keep if time==2000

grmap mean_share2 using CNTR_coords3_prova.dta, id(_ID) t(2000) ///
    clmethod(quantile) cln(4) ///
    fcolor("230 245 230" "179 225 179" "102 194 102" "35 139 69") ///
    ndfcolor(white) ///
    ocolor(black ..) osize(thin ..) ///
    graphregion(color(white)) ///
    legend(cols(1) size(small))
restore



capture restore
preserve
keep if time==2000

grmap mean_share3 using CNTR_coords3_prova.dta, id(_ID) t(2000) ///
    clmethod(quantile) cln(4) ///
    fcolor("230 245 230" "179 225 179" "102 194 102" "35 139 69") ///
    ndfcolor(white) ///
    ocolor(black ..) osize(thin ..) ///
    graphregion(color(white)) ///
    legend(cols(1) size(small))
restore
