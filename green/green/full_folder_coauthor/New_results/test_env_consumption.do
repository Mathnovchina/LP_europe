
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
***********
*******
*consumi e investimenti green*
gen gov11_log=ln(env_investment_const_2015)
gen dgov11_log=d.gov11_log
gen peci1_log=ln(env_consumption_const_2015)
 gen dpeci1_log=d.peci1_log
 ***********


foreach var in 1 {
  gen nsl`var'lrgov11 =  L`var'.dgov11_log
  gen nsl`var'lrpeci1 =  L`var'.dpeci1_log

}


foreach var in 1 {
  gen sl`var'lrgov11 = slack * L`var'.dgov11_log
  gen sl`var'lrpeci1 = slack * L`var'.dpeci1_log

}

****
gen g_y=env_consumption_const_2015/gdp_const_2015
gen dgov_log= (dpeci1_log) * (l.g_y)
gen dgov_log= (a)* (l.g_y)

***************



gen slgov = dgov_log*slack
gen nslgov = dgov_log
*********
*****
gen y= gdp_log
gen  g_i=peci1_log

******
*
foreach x in y {
forv h = 0/8 {
gen  y`h' = (f`h'.`x'- l.`x' )	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}


gen g_inv=env_consumption_const_2015/gdp_const_2015
********
foreach x in g_i {
forv h = 0/8 {
gen G_mil_sl`h' = (f`h'.`x' - l.`x')* l.g_inv	* (slack)	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
foreach x in g_i {
forv h = 0/8 {
gen G_mil_nsl`h' = (f`h'.`x' - l.`x')* l.g_inv	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
********************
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






*****************
**************
eststo clear
cap drop b b1 u d u1 d1 Years Zero Fkplinh* Fdifflinh* multlinh* seylinh*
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

forvalues i = 0/4 {
   xi: ivreg2 f`i'cumuly   (g`i'cumulg g`i'cumulg_ns = slgov nslgov)   sl1int nsl1int sl1lrgov11 nsl1lrgov11 sl1lrpeci1 nsl1lrpeci1 sl1lrpeci nsl1lrpeci  sl1lrgdp nsl1lrgdp   i.time i.cou, dkraay(1) ///
partial ( sl1lrgdp nsl1lrgdp  i.time   i.cou)

    // Salvataggio statistiche di Kleibergen-Paap
    gen Fkplinh`i'  = e(widstat)
    gen Fdifflinh`i' = Fkplinh`i' - 23.1085

    // Salvataggio coefficiente e errore standard
    gen multlinh`i' = _b[g`i'cumulg]
    gen seylinh`i'   = _se[g`i'cumulg]
//test

*test g`i'cumulg= g`i'cumulg_ns	
 * gen ptestdiffh`i' = r(p)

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
  title(Response of Y to G_Green, size(medium) color(black)) graphregion(color(white))
  *****************


cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "gdp_.gph", replace
********

*****************






replace g_y= env_consumption_const_2015/gfcf_private_const_2015
*replace dgov_log= (a) * (l.g_y)
replace dgov_log= (dpeci1_log) * (l.g_y)




replace slgov = dgov_log*slack
replace nslgov = dgov_log
*********
*****
replace y= inv_log
replace  g_i=peci1_log

******
*
foreach x in y {
forv h = 0/8 {
replace y`h' = (f`h'.`x'- l.`x' )	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}


replace g_inv=env_consumption_const_2015/gfcf_private_const_2015
********
foreach x in g_i {
forv h = 0/8 {
replace G_mil_sl`h' = (f`h'.`x' - l.`x')* l.g_inv	* (slack)	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
foreach x in g_i {
forv h = 0/8 {
replace G_mil_nsl`h' = (f`h'.`x' - l.`x')* l.g_inv	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
********************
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






*****************
**************
eststo clear
cap drop b b1 u d u1 d1 Years Zero Fkplinh* Fdifflinh* multlinh* seylinh*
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

forvalues i = 0/4 {
   xi: ivreg2 f`i'cumuly   (g`i'cumulg g`i'cumulg_ns = slgov nslgov) sl1lrgdp nsl1lrgdp  sl1lrgov11 nsl1lrgov11 sl1lrpeci1 nsl1lrpeci1 sl1lrpeci nsl1lrpeci  sl1int nsl1int   sl1lrinv nsl1lrinv   i.time i.cou, dkraay(1) ///
partial (sl1lrgov11 nsl1lrgov11 sl1lrpeci1 nsl1lrpeci1 sl1lrpeci nsl1lrpeci    sl1lrinv nsl1lrinv  i.time i.cou)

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
  title(Response of INV to G_Green, size(medium) color(black)) graphregion(color(white))
  *****************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "inv_.gph", replace
********
********
*****
replace y= totemp_log
replace  g_i=peci1_log

******
*
foreach x in y {
forv h = 0/8 {
replace  y`h' = (f`h'.`x'- l.`x' )	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}



*************



replace g_inv=(env_consumption_const_2015/workers_thousands)/100


****
replace g_y=(env_consumption_const_2015/workers_thousands)/100
replace dgov_log= (dpeci1_log) * (l.g_y)
***************



replace slgov = dgov_log*slack
replace nslgov = dgov_log
*********


********
foreach x in g_i {
forv h = 0/8 {
replace G_mil_sl`h' = (f`h'.`x' - l.`x')* l.g_inv	* (slack)	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
foreach x in g_i {
forv h = 0/8 {
replace G_mil_nsl`h' = (f`h'.`x' - l.`x')* l.g_inv	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
********************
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






*****************
**************
eststo clear
cap drop b b1 u d u1 d1 Years Zero Fkplinh* Fdifflinh* multlinh* seylinh*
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

forvalues i = 0/4 {
   xi: ivreg2 f`i'cumuly   (g`i'cumulg g`i'cumulg_ns = slgov nslgov) sl1lremp nsl1lremp sl1int nsl1int    sl1lrgov11 nsl1lrgov11 sl1lrpeci1 nsl1lrpeci1 sl1lrpeci nsl1lrpeci   i.time i.cou, dkraay(1) ///
partial (   i.time i.cou)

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
  title(Response of Emp to G_Green, size(medium) color(black)) graphregion(color(white))
  *****************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "emp_.gph", replace
********
**********
*****
*****
replace y= prod_log
replace  g_i=peci1_log

******
*
foreach x in y {
forv h = 0/8 {
replace  y`h' = (f`h'.`x'- l.`x' )	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}



foreach x in g_i {
forv h = 0/8 {
replace G_mil_sl`h' = (f`h'.`x' - l.`x') * 	(slack)	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
foreach x in g_i {
forv h = 0/8 {
replace G_mil_nsl`h' = (f`h'.`x' - l.`x')	// Use for cumulative IRF
*gen `x'`h' = f`h'.`x' - l.f`h'.`x'		// Use for usual IRF

}
}
************
********************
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





replace slgov = dpeci1_log*slack
replace nslgov = dpeci1_log
*********

*****************
**************
eststo clear
cap drop b b1 u d u1 d1 Years Zero Fkplinh* Fdifflinh* multlinh* seylinh*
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

forvalues i = 0/4 {
   xi: ivreg2 f`i'cumuly   (g`i'cumulg g`i'cumulg_ns = slgov nslgov) sl1lprod nsl1lprod sl1int nsl1int    sl1lrgov11 nsl1lrgov11 sl1lrpeci1 nsl1lrpeci1 sl1lrpeci nsl1lrpeci   i.time i.cou, dkraay(1) ///
partial ( i.time i.cou)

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
  title(Response of Prod to G_Green, size(medium) color(black)) graphregion(color(white))
  *****************

cd "/Users/giovannaciaffi/Dropbox/green/grafici/non_linear"
graph save "prod_.gph", replace
********
**
graph combine "gdp_.gph" "inv_.gph" "emp_.gph" "prod_.gph" , plotregion(fcolor(white)) graphregion(fcolor(white))
graph export figure_nonlinear1.png , width(1500) height(1100) replace
graph save "figure_nonlinear1.gph", replace
graph export figure_nonlinear1.eps
********
