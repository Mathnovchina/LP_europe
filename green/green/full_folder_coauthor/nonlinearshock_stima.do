* Interagisci lag con la dummy slack11
gen lgov_slack1 = l.dgov1_log * slack1
gen lgov_nsl   = l.dgov1_log * (1-slack1)

gen lgdp_slack1 = l.dgdp_log * slack1
gen lgdp_nsl   = l.dgdp_log * (1-slack1)

gen lpeci_slack1 = l.dpeci_log * slack1
gen lpeci_nsl   = l.dpeci_log * (1-slack1)

* Stima modello con regressori interagiti
ml model lf linearregression ///
   (Betas: dgov1_log = lgov_slack1 lgov_nsl lgdp_slack1 lgdp_nsl lpeci_slack1 lpeci_nsl i.time i.cou) ///
   (Variance:), vce(cluster cou)

ml maximize
predict res_all
gen shock_inter = dgov1_log - res_all
**********************
*investimenti*
****************
ml model lf linearregression (Betas: dgov11_log= l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int i.time i.cou) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a=dgov11_log-res
drop res
************

gen lgov_slack1 = l.dgov11_log * slack1
gen lgov_nsl   = l.dgov11_log * (1-slack1)

gen lgdp_slack1 = l.dgdp_log * slack1
gen lgdp_nsl   = l.dgdp_log * (1-slack1)

gen lpeci_slack1 = l.dpeci_log * slack1
gen lpeci_nsl   = l.dpeci_log * (1-slack1)


gen lpeci1_slack1 = l.dpeci1_log * slack1
gen lpeci1_nsl   = l.dpeci1_log * (1-slack1)

gen lirate_slack1 = l.long_int * slack1
gen lirate_nsl   = l.long_int * (1-slack1)

********
* Stima modello con regressori interagiti
ml model lf linearregression ///
   (Betas: dgov11_log = lgov_slack1 lgov_nsl lgdp_slack1 lgdp_nsl lpeci1_slack1 lirate_slack1 lirate_nsl lpeci1_nsl lpeci_slack1 lpeci_nsl i.time i.cou) ///
   (Variance:), vce(cluster cou)

ml maximize
predict res_all
gen shock_inter = dgov11_log - res_all
************


*******consumi******

***********
ml model lf linearregression (Betas: dpeci1_log= l.dgov11_log l.dgdp_log l.dpeci_log l.dpeci1_log l.long_int i.time i.cou) (Variance:), vce(cluster cou)
ml maximize
predict res
gen a=dpeci1_log-res
drop res
*********

* Interazioni con slack1
gen lgov_slack1   = l.dgov11_log * slack1
gen lgov_nsl     = l.dgov11_log * (1 - slack1)

gen lgdp_slack1   = l.dgdp_log   * slack1
gen lgdp_nsl     = l.dgdp_log   * (1 - slack1)

gen lpeci_slack1  = l.dpeci_log  * slack1
gen lpeci_nsl    = l.dpeci_log  * (1 - slack1)

gen lpeci1_slack1 = l.dpeci1_log * slack1
gen lpeci1_nsl   = l.dpeci1_log * (1 - slack1)

gen lirate_slack1 = l.long_int   * slack1
gen lirate_nsl   = l.long_int   * (1 - slack1)

* Stima con regressori interagiti (depvar = dpeci1_log)
ml model lf linearregression ///
   (Betas: dpeci1_log = ///
           lgov_slack1 lgov_nsl ///
           lgdp_slack1 lgdp_nsl ///
           lpeci_slack1 lpeci_nsl ///
           lpeci1_slack1 lpeci1_nsl ///
           lirate_slack1 lirate_nsl ///
           i.time i.cou) ///
   (Variance:), vce(cluster cou)

ml maximize
predict res_all
gen shock_inter = dpeci1_log - res_all
