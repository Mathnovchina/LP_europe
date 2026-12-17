
use "/Users/giovannaciaffi/Dropbox/green/CNTR_RG_20M_2024_3035/CNTR_data_merged.dta"
rename CNTR_ID geo
merge 1:m geo using "/Users/giovannaciaffi/Dropbox/green/dataset_new.dta"
keep if _merge==3
tab geo

grmap d using CNTR_coords3.dta, id(_ID) t(2000) ///
   fcolor(Blues) 
grmap boom using CNTR_coords3.dta, id(_ID) t(2000) ///
   fcolor(Blues) 
   *******
grmap boom_map, ///
    mapfile(CNTR_coords3.dta) ///
    id(_ID) ///
    clmethod(unique) ///
    fcolor(Blues Blues gs14) ///
    ocolor(black black black) ///
    title("2000")

grmap gdp_nominal using CNTR_coords3.dta, id(_ID) t(2000)


grmap slack using CNTR_coords3.dta, id(_ID) t(2010) 
grmap slack using CNTR_coords3.dta, id(_ID) t(2010) ///
    clmethod(custom) clb(0 5 15) ///
    fcolor(gs14 sand) ///
    ndfcolor(gs8) ///
    ocolor(gs10 ..) osize(thin ..) ///
    graphregion(color(white)) ///
    legend(order(1 ". = No data" 2 "10 = Yes" 3 "0"))

grmap slack using CNTR_coords3.dta, id(_ID) t(2010) ///
    clmethod(custom) clb(0 0.5 1.5) ///
    fcolor(gs14 sand) ///
    ndfcolor(gs8) ///
    ocolor(gs10 ..) osize(thin ..) ///
    graphregion(color(white)) ///
    legend(order(1 "High Income" 2 "Low Income" 3 "No data"))


grmap D_LI using CNTR_coords3.dta, id(_ID) t(2010) ///
    clmethod(custom) clb(0 0.5 1.5) ///
    fcolor(ltblue navy) ///
    ndfcolor(white) ///
    ocolor(black ..) osize(thin ..) ///
    graphregion(color(white)) 

grmap slack using CNTR_coords3.dta, id(_ID) t(2000) ///
    clmethod(custom) clb(0 0.5 1.5) ///
    fcolor(ltblue navy) ///
    ndfcolor(white) ///
    ocolor(black ..) osize(thin ..) ///
    graphregion(color(white)) ///
    legend(order(2 "High income" 3 "Low income" 1 "Missing (UK)") ///
           cols(1) size(small))
* dummy = 0/1
grmap gdp_nominal using CNTR_coords3.dta, id(_ID) t(2000) ///
    clmethod(custom) clb(0 0.5 1.5) ///
    fcolor(gs14 navy) ///
    ndfcolor(gs10) ///
    ocolor(black ..) osize(vthin ..) ///
    graphregion(color(white)) ///
    legend(order(1 "0 = No" 2 "1 = Yes"))


gen boom = D_LI
replace boom=. if geo=="UK"

grmap boom using CNTR_coords3.dta, id(_ID) t(2000)

grmap D_LI using CNTR_coords3.dta, id(_ID) t(2000)

spmap boom using CNTR_coords3.dta, id(_ID) ///
    clmethod(unique) ///
    ndcolor(gs14)
  

spmap D_LI1 using CNTR_coords3.dta, id(_ID) ///
    clmethod(unique) ///
    ndcolor(gs14)


grmap D_LI1 using CNTR_coords3.dta, id(_ID)
gen D_LI1=D_LI if geo!= "UK"
grmap D_LI using CNTR_coords3.dta, id(_ID) t(2010) ///
   fcolor(Blues) 

   grmap slack using CNTR_coords3.dta, id(_ID) t(2010) ///
      fcolor(Blues) 
	  
	  grmap x1 using CNTR_coords3.dta, id(_ID)t(2010) 


grmap total_RD using eucoords.dta, id(_ID) t(2010) ///
   fcolor(Blues) shading(10)

***f
spmap boom using CNTR_coords3_EU.dta, id(_ID) ///
    clmethod(unique) ///
    ndcolor(gs14)
