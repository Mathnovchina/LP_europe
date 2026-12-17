****************

*criterio 2014* *ZONA A*
gen slack = 0
replace slack = 1 if Region == "BG31" | Region == "BG32"| Region == "BG33"|Region == "BG34"|Region == "BG42"|Region == "BG41"
replace slack = 1 if Region =="EE00"|Region =="EL25"|Region =="EL23"|Region =="EL22"|Region =="EL21"||Region =="EL11"|Region =="EL12"|Region =="EL14"
replace slack = 1 if Region =="EL43"|Region =="EL41"| |Region =="EL24"|Region =="EL13"| Region=="ES70"|Region=="ES43"|Region=="ES61"|Region=="ES42"|Region=="ES62"
replace slack = 1 if Region=="ES64"
replace slack = 1 if Region=="ITF2"|Region=="ITF3"|Region=="ITF4"|Region=="ITF5"|Region=="ITF6"|Region=="ITG1"|Region=="ITG2"
replace slack = 1 if Region=="LV00"|Region=="LT00"
replace slack = 1 if Region=="HU21"|Region=="HU22"|Region=="HU23"|Region=="HU31"|Region=="HU32"|Region=="HU33"
replace slack = 1 if Region=="MT00"|Region=="RO11"|Region=="RO12"|Region=="RO21"|Region=="RO22"|Region=="RO31"|Region=="RO41"|Region=="RO42"
replace slack = 1 if Region=="SK02"|Region=="SK03"|Region=="SK04"|Region=="SI01"|Region=="FI1D"|Region=="UKK3"|Region=="UKL1"|Region=="UKC1"
replace slack = 1 if Region == "CZ02"
replace slack=1 if Region == "CZ03"
replace slack=1 if Region=="CZ05" 
replace slack=1 if Region == "CZ04"| Region == "CZ06"| Region=="CZ07"| Region=="CZ08"
**********************
gen g_y=env__inv/deflated_GDP
gen g_y= green/deflated_GDP
replace g_y=env__consu/deflated_GDP
replace dgov_log= (a) * (g_y)
**********

replace dgov_log= (a)
*******************
replace dgov_log= (dgov1_log)
******

replace slgov = dgov_log*slack
replace nslgov = dgov_log
***************

foreach var in 1 {
  
  gen sl`var'lrgdp = slack*L`var'.dgdp_log
  gen sl`var'lrgov = slack*L`var'.dgov1_log
   *gen sl`var'lrbus = slack*L`var'.dbusiness_log
   gen sl`var'lrpeci = slack*L`var'.dpeci_log
  gen sl`var'lremp= slack*L`var'.dtotemp
gen sl`var'int= slack*L`var'.long_int
  *gen sl`var'lrlf= slack*L`var'.dfl_log
*gen sl`var'shock1= slack*L`var'.shock1
}
foreach var in 1 {
  
  gen sl`var'lrinv = slack*L`var'.dinv_log
}
foreach var in 1 {
  
  gen sl`var'lprod = slack*L`var'.dprod_log
}

foreach var in 1 {
  gen nsl`var'lrgdp = L`var'.dgdp_log
  gen nsl`var'lrgov = L`var'.dgov1_log
   *gen nsl`var'lrbus = (1-slack)*L`var'.dbusiness_log
   gen nsl`var'lrpeci = L`var'.dpeci_log
  gen nsl`var'lremp= L`var'.dtotemp
gen nsl`var'int= L`var'.long_int
  *gen nsl`var'lrlf= (1-slack)*L`var'.dfl_log
*gen nsl`var'shock1= (1-slack)*L`var'.shock1
}

foreach var in 1 {
  gen nsl`var'lrinv = L`var'.dinv_log
}
foreach var in 1 {
  gen nsl`var'lprod = L`var'.dprod_log
}
*************
*************
*replace slgov = a*slack
*replace nslgov = a*(1-slack)
**********

replace g_y= green/deflated_GDP
replace dgov_log= (a) * (l.g_y)
replace dgov_log= (dgov1_log) * (l.g_y)


replace g_y=green/inv
replace dgov_log= (a) * (l.g_y)

replace g_y=env__inv/inv
replace dgov_log= (a) * (l.g_y)

replace g_y=env__inv/deflated_GDP
replace dgov_log= (a) * (l.g_y)

replace g_y=env__consu/inv
replace dgov_log= (a) * (g_y)

replace g_y=governo_r/business_r
replace dgov_log=  (a) * (g_y)

**********



replace g_y=green/ths_wpeople
replace dgov_log=  (a) * (l.g_y)
replace dgov_log=dgov_log/100

replace g_y=env__inv/ths_wpeople
replace dgov_log= (a) * (l.g_y)
replace dgov_log=dgov_log/100


replace g_y=env__consu/ths_wpeople
replace dgov_log=  (a) * (g_y)
replace dgov_log=dgov_log/100

*******************
******

replace slgov = dgov_log*slack
replace nslgov = dgov_log
*********
*************
replace y= gdp_log
replace  g_i=gov11_log
replace g_i=peci_log
gen g_i= peci1_log
*****
*************
replace y= inv_log
replace g_i=peci1_log

*****
************
replace y= prod_log
replace g_i=gov11_log

***********
replace y= totemp_log
gen g_i=gov1_log
****
foreach x in y {
forv h = 0/8 {
gen  y`h' = (f`h'.`x'- l.`x' )	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
gen g_inv=green/deflated_GDP
gen g_inv=env__inv/deflated_GDP
gen g_inv=env__consu/deflated_GDP

replace g_inv=green/inv
replace g_inv=env__inv/inv
replace g_inv=env__consu/inv

replace g_inv=(green/ths_wpeople)/100
replace g_inv=(env__inv/ths_wpeople)/100
replace g_inv=(env__consu/ths_wpeople)/100


***********+
**********
foreach x in g_i {
forv h = 0/8 {
gen G_mil_sl`h' = (f`h'.`x' - l.`x')* (g_inv)	* (slack)	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
foreach x in g_i {
forv h = 0/8 {
gen G_mil_nsl`h' = (f`h'.`x' - l.`x')* (g_inv)	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}


*********
foreach x in g_i {
forv h = 0/8 {
replace G_mil_sl`h' = (f`h'.`x' - l.`x') 	* (slack)	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
foreach x in g_i {
forv h = 0/8 {
replace G_mil_nsl`h' = (f`h'.`x' - l.`x') 	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
*************************
************
gen g0cumulg = G_mil_sl0
gen g1cumulg = G_mil_sl0 + G_mil_sl1
gen g2cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2
gen g3cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3
gen g4cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4
gen g5cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4 + G_mil_sl5
gen g6cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4 + G_mil_sl5+ G_mil_sl6
gen g7cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4 + G_mil_sl5+ G_mil_sl6+G_mil_sl7
gen g8cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4 + G_mil_sl5+ G_mil_sl6+G_mil_sl7+ G_mil_sl8
*********************************

***********
gen g0cumulg_ns = G_mil_nsl0
gen g1cumulg_ns = G_mil_nsl0 + G_mil_nsl1
gen g2cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2
gen g3cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3
gen g4cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4
gen g5cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4 + G_mil_nsl5
gen g6cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4 + G_mil_nsl5+ G_mil_nsl6
gen g7cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4 + G_mil_nsl5+ G_mil_nsl6+G_mil_nsl7
gen g8cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4 + G_mil_nsl5+ G_mil_nsl6+G_mil_nsl7+ G_mil_nsl8
***********************


********
*********
gen focumuly = y0
rename focumuly f0cumuly
gen f1cumuly = y0 + y1
gen f2cumuly = y0 + y1 + y2
gen f3cumuly = y0 + y1 + y2 + y3
gen f4cumuly = y0 + y1 + y2 + y3 + y4
gen f5cumuly = y0 + y1 + y2 + y3 + y4 + y5
gen f6cumuly = y0 + y1 + y2 + y3 + y4 + y5 + y6
gen f7cumuly = y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7
gen f8cumuly = y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7 + y8
*******************
**************
eststo clear
cap drop b b1 u d u1 d1 Years Zero
*cap drop b u d Years Zero
*nsl1lrgov sl1lrgov nsl1lrpeci sl1lrpeci*

gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen b1=0
gen u=0
gen d=0
gen u1=0
gen d1=0

forvalues i = 0/5 {
   xi: ivreg2 f`i'cumuly   (g`i'cumulg g`i'cumulg_ns = slgov nslgov) sl1lremp nsl1lremp sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1  sl1int nsl1int nsl1lrgdp sl1lrgdp   i.time i.cou, dkraay(`i') ///
partial (sl1lremp nsl1lremp sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci sl1lrpeci1 nsl1lrpeci1 nsl1lrgdp sl1lrgdp  sl1int nsl1int i.time i.cou)

    // Salvataggio statistiche di Kleibergen-Paap
    gen Fkplinh`i'  = e(widstat)
    gen Fdifflinh`i' = Fkplinh`i' - 23.1085

    // Salvataggio coefficiente e errore standard
    gen multlinh`i' = _b[g`i'cumulg]
    gen seylinh`i'   = _se[g`i'cumulg]

    // Inserimento nei vettori per il grafico
    replace b  = _b[g`i'cumulg_ns] if _n == `i'+1
    replace b1 =_b[g`i'cumulg]  if _n == `i'+1
     replace u = _b[g`i'cumulg_ns] + 1 * _se[g`i'cumulg_ns] if _n == `i'+1
    replace d = _b[g`i'cumulg_ns] - 1 * _se[g`i'cumulg_ns] if _n == `i'+1
    replace u1 = _b[g`i'cumulg] + 1 * _se[g`i'cumulg] if _n == `i'+1
    replace d1 = _b[g`i'cumulg] - 1 * _se[g`i'cumulg] if _n == `i'+1

    eststo
}




twoway ///
   (rarea u d Years, fcolor(ltblue ) fintensity(none) lcolor(white) lwidth(none) lpattern(solid)) ///
 (line b Years, lcolor(blue) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line b1 Years, lcolor(red) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line u1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)) ///
  (line d1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)), legend (off)  ///legend(order(2 3) label(2 "all others years") label(3 "GFC") )  ///
  title(Response of INV to G_GreenI, size(medium) color(black)) graphregion(color(white))
  *****************
*******************
******spesa totale*****
replace g_y=GVA_nonm/GDP
replace dgov_log= (a1) * (g_y)
**********
*******************
******

gen slgov = dgov_log*slack
gen nslgov = dgov_log
***************

*creo i lag*
foreach var in 1 {
  
  gen sl`var'lrgdp = slack*L`var'.dgdp_log
  gen sl`var'lrgov = slack*L`var'.dgov1_log
   gen sl`var'lrbus = slack*L`var'.dbusiness_log
   gen sl`var'lrpeci = slack*L`var'.dpeci_log
  gen sl`var'lremp= slack*L`var'.dtotemp
  gen sl`var'lrlf= slack*L`var'.dfl_log
*gen sl`var'shock1= slack*L`var'.shock1
}


foreach var in 1 {
  
  gen nsl`var'lrgdp = L`var'.dgdp_log
  gen nsl`var'lrgov = L`var'.dgov1_log
   gen nsl`var'lrbus = L`var'.dbusiness_log
   gen nsl`var'lrpeci = L`var'.dpeci_log
  gen nsl`var'lremp= L`var'.dtotemp
  gen nsl`var'lrlf= L`var'.dfl_log
*gen nsl`var'shock1= (1-slack)*L`var'.shock1
}
**********
*************
*replace slgov = a*slack
*replace nslgov = a*(1-slack)
**********

replace g_y=GVA_nonm/GDP
replace dgov_log= (a1) * (g_y)
**********
*******************
******

replace slgov = dgov_log*slack
replace nslgov = dgov_log
*********
*************
replace y= gdp_log
replace g_i=peci_log
*****
foreach x in y {
forv h = 0/8 {
replace y`h' = (f`h'.`x'- l.`x' )	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
replace g_inv=GVA_nonm/GDP

***********+
**********
foreach x in g_i {
forv h = 0/8 {
gen G_mil_sl`h' = (f`h'.`x' - l.`x')* (l.g_inv)	* (slack)	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
foreach x in g_i {
forv h = 0/8 {
gen G_mil_nsl`h' = (f`h'.`x' - l.`x') * (l.g_inv)	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
*************************
************
gen g0cumulg = G_mil_sl0
gen g1cumulg = G_mil_sl0 + G_mil_sl1
gen g2cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2
gen g3cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3
gen g4cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4
gen g5cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4 + G_mil_sl5
gen g6cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4 + G_mil_sl5+ G_mil_sl6
gen g7cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4 + G_mil_sl5+ G_mil_sl6+G_mil_sl7
gen g8cumulg = G_mil_sl0 + G_mil_sl1 + G_mil_sl2 + G_mil_sl3 + G_mil_sl4 + G_mil_sl5+ G_mil_sl6+G_mil_sl7+ G_mil_sl8
*********************************

***********
gen g0cumulg_ns = G_mil_nsl0
gen g1cumulg_ns = G_mil_nsl0 + G_mil_nsl1
gen g2cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2
gen g3cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3
gen g4cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4
gen g5cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4 + G_mil_nsl5
gen g6cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4 + G_mil_nsl5+ G_mil_nsl6
gen g7cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4 + G_mil_nsl5+ G_mil_nsl6+G_mil_nsl7
gen g8cumulg_ns = G_mil_nsl0 + G_mil_nsl1 + G_mil_nsl2 + G_mil_nsl3 + G_mil_nsl4 + G_mil_nsl5+ G_mil_nsl6+G_mil_nsl7+ G_mil_nsl8
***********************


********
*********
gen focumuly = y0
rename focumuly f0cumuly
gen f1cumuly = y0 + y1
gen f2cumuly = y0 + y1 + y2
gen f3cumuly = y0 + y1 + y2 + y3
gen f4cumuly = y0 + y1 + y2 + y3 + y4
gen f5cumuly = y0 + y1 + y2 + y3 + y4 + y5
gen f6cumuly = y0 + y1 + y2 + y3 + y4 + y5 + y6
gen f7cumuly = y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7
gen f8cumuly = y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7 + y8
*******************
**************
eststo clear
cap drop b b1 u d u1 d1 Years Zero
*cap drop b u d Years Zero
*nsl1lrgov sl1lrgov nsl1lrpeci sl1lrpeci*

gen Years = _n-1 if _n<=5
gen Zero =  0    if _n<=5
gen b=0
gen b1=0
gen u=0
gen d=0
gen u1=0
gen d1=0





forvalues i = 0/4{
    xi: ivreg2 f`i'cumuly   (g`i'cumulg g`i'cumulg_ns = slgov nslgov)  sl1lrint nsl1lrint sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci sl1lrbus nsl1lrbus i.time i.reg, dkraay(`i') ///
        partial (sl1lrgov nsl1lrgov sl1lrpeci nsl1lrpeci nsl1lrgdp sl1lrgdp  i.time i.reg) 

    // Salvataggio statistiche di Kleibergen-Paap
    gen Fkplinh`i'  = e(widstat)
    gen Fdifflinh`i' = Fkplinh`i' - 23.1085

    // Salvataggio coefficiente e errore standard
    gen multlinh`i' = _b[g`i'cumulg]
    gen seylinh`i'   = _se[g`i'cumulg]

    // Inserimento nei vettori per il grafico
    replace b  = _b[g`i'cumulg_ns] if _n == `i'+1
    replace b1 =_b[g`i'cumulg]  if _n == `i'+1
     replace u = _b[g`i'cumulg_ns] + 1 * _se[g`i'cumulg_ns] if _n == `i'+1
    replace d = _b[g`i'cumulg_ns] - 1 * _se[g`i'cumulg_ns] if _n == `i'+1
    replace u1 = _b[g`i'cumulg] + 1 * _se[g`i'cumulg] if _n == `i'+1
    replace d1 = _b[g`i'cumulg] - 1 * _se[g`i'cumulg] if _n == `i'+1

    eststo
}




twoway ///
   (rarea u d Years, fcolor(ltblue ) fintensity(none) lcolor(white) lwidth(none) lpattern(solid)) ///
 (line b Years, lcolor(blue) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line b1 Years, lcolor(red) lwidth(medium) lpattern(solid) connect(direct)) ///
  (line u1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)) ///
  (line d1 Years, lcolor(red) lwidth(medium) lpattern(dash) connect(direct)), legend (off)  ///legend(order(2 3) label(2 "all others years") label(3 "GFC") )  ///
  title(Response of Y to G_IN, size(medium) color(black)) graphregion(color(white))
  *****************
