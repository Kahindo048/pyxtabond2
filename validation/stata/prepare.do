version 17
set more off
clear all
* Version of xtabond2 used for the golden masters (plan point D.1.2)
which xtabond2
webuse abdata, clear
save "../data/abdata.dta", replace
exit, clear
