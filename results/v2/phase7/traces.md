### 1. Early-warning alert before a disruption

Network test-00031, decision day 233; selection: cycle with early-warning alerts only; coordinator reassessed risk.  
Route: `monitor -> coordinator -> forecast -> coordinator -> audit`; tool calls 3; latency 0.31 s

```
[monitoring] alert 24 '[supplier allocation notice] site IN-02 has placed midazolam on allocation.' -> allocation; node=MFR-IN-02 candidates=['MFR-IN-02'] ambiguous=False status=confirmed (observed day 233)
[coordinator:rule] -> forecast  (reassess supplier risk (early warnings)); allowed=['diagnose', 'forecast', 'audit', 'end']
[forecasting] Phase 3 F30 top [('MFR-US-01', 0.034), ('MFR-EU-03', 0.027), ('API-IN-01', 0.013)]; high_risk=[]; max|dF30|=0.0119; excluded_active=['MFR-EU-00', 'MFR-IN-02']
[coordinator:rule] -> audit  (risk change not material - no scenario update); allowed=['diagnose', 'audit', 'end']
[audit:template] recommendation: no new plan executed - the plan in force continues
```

### 2. High-risk supplier requiring preparation

Network test-00000, decision day 233; selection: forecast high-risk ['MFR-EU-01']; plan raised stock (max m 1.95).  
Route: `monitor -> coordinator -> diagnose -> coordinator -> forecast -> coordinator -> scenarios -> coordinator -> plan -> compliance -> safety -> execute -> audit`; tool calls 9; latency 2.95 s

```
[monitoring] alert 8 '[supplier allocation notice] a EU-based manufacturer has placed dexmedetomidine on allocat' -> allocation; node=MFR-EU-01 candidates=['MFR-EU-01'] ambiguous=True status=uncertain (observed day 227)
[monitoring] inventory_discrepancy  {'planned_total': 215812.74223454733, 'observed_total': 288407.4609282194, 'rel_gap': 0.3363782784186833, 'weeks_after_plan': 3, 'plan': '0ed5de475e86acc3', 'warning': 'planned improvement is not an executed improvement'}
[coordinator:rule] -> diagnose  (entity resolution for ambiguous alerts [8]); allowed=['diagnose', 'forecast', 'audit', 'end']
[diagnosis] entity resolution alert 8: candidates ['MFR-EU-01'] -> MFR-EU-01 (deterministic_elimination, conf 0.5)
[diagnosis] active=[] inactive_links=[] unresolved_reports=0; 
[coordinator:rule] -> forecast  (reassess supplier risk (trigger)); allowed=['forecast', 'audit', 'end']
[forecasting] Phase 3 F30 top [('MFR-EU-01', 0.127), ('MFR-US-00', 0.021), ('API-IN-00', 0.019)]; high_risk=['MFR-EU-01']; max|dF30|=0.0543; excluded_active=[]
[coordinator:rule] -> scenarios  (material risk / evidence change: update scenarios); allowed=['scenarios', 'audit', 'end']
[scenario] 50 scenarios (1 diagnosis branches), exp. availability loss 0.0675, change vs plan in force -0.0072; top S_NONE|b0 w=0.755
[coordinator:rule] -> plan  (material scenario change / evidence / scheduled re-plan); allowed=['plan', 'audit', 'end']
[planning] LP status 0 attempt 1: m=[1.48, 1.22, 1.19, 1.0, 1.51, 1.35, 1.95, 1.29, 1.36] expected cost 1,153,911; planned unmet next 4 wk 0 (planned)
[compliance] approved=True violations=[] warnings=[]
[safety] approved=True failures=[]
[safety] authorisation issued for plan d0ed09e025d73131 (day 233)
[execution gateway] committed plan d0ed09e025d73131 from day 233; executed {'stock_mult': [1.3514, 1.0552, 1.048, 1.0, 1.4816, 1.1711, 1.711, 1.122, 1.377], 'share': [1.0, 0.3634, 0.6366, 0.4188, 0.5812, 1.0, 0.0, 0.4683, 0.5317, 0.2122, 0.7878, 1.0, 0.0, 0.7016, 0.2984, 1.0, 0.0]}
[audit:template] recommendation: executed plan d0ed09e025d73131: stock multipliers [1.48, 1.22, 1.19, 1.0, 1.51, 1.35, 1.95, 1.29, 1.36]
```

### 3. Confirmed (reported) disruption requiring recovery

Network test-00031, decision day 184; selection: disruption report on a network node; diagnosis active; plan executed.  
Route: `monitor -> coordinator -> diagnose -> coordinator -> forecast -> coordinator -> scenarios -> coordinator -> plan -> compliance -> safety -> execute -> audit`; tool calls 12; latency 6.0 s

```
[monitoring] alert 20 '[FDA warning letter] CGMP violations at IN plant #2; corrective actions required.' -> warning_letter; node=MFR-IN-02 candidates=['MFR-IN-02'] ambiguous=True status=uncertain (observed day 160)
[monitoring] alert 21 '[unverified report] Possible api constraint at MFR-IN-02.' -> api_constraint; node=MFR-IN-02 candidates=['MFR-IN-02'] ambiguous=False status=uncertain (observed day 165)
[monitoring] alert 22 '[supplier notification] Supply from MFR-IN-02 affected (regulatory action).' -> regulatory_action; node=MFR-IN-02 candidates=['MFR-IN-02'] ambiguous=False status=confirmed (observed day 176)
[monitoring] alert 23 '[unverified report] Possible api constraint at API maker IN-00.' -> api_constraint; node=API-IN-00 candidates=['API-IN-00'] ambiguous=False status=uncertain (observed day 181)
[coordinator:rule] -> diagnose  (entity resolution for ambiguous alerts [20]); allowed=['diagnose', 'forecast', 'audit', 'end']
[diagnosis] entity resolution alert 20: candidates ['MFR-IN-02'] -> MFR-IN-02 (deterministic_elimination, conf 0.9)
[diagnosis] active=['MFR-EU-00', 'MFR-IN-02'] inactive_links=[] unresolved_reports=0; MFR-EU-00 unknown active=True observed_loss=0.4034 est_loss=0.386(piml) residual_q50=181.0d; MFR-IN-02 regulatory_action active=True observed_loss=0.0 est_loss=0.2065(piml) residual_q50=246.0d
[coordinator:rule] -> forecast  (reassess supplier risk (trigger)); allowed=['forecast', 'audit', 'end']
[forecasting] Phase 3 F30 top [('MFR-EU-03', 0.029), ('MFR-US-01', 0.025), ('API-IN-00', 0.014)]; high_risk=[]; max|dF30|=None; excluded_active=['MFR-EU-00', 'MFR-IN-02']
[coordinator:rule] -> scenarios  (material risk / evidence change: update scenarios); allowed=['scenarios', 'audit', 'end']
[scenario] 63 scenarios (3 diagnosis branches), exp. availability loss 0.1249, change vs plan in force None; top S_NONE|b1 w=0.43
[coordinator:rule] -> plan  (material scenario change / evidence / scheduled re-plan); allowed=['plan', 'audit', 'end']
[planning] LP status 0 attempt 1: m=[1.03, 1.28, 1.06, 1.0, 1.0, 1.0] expected cost 47,320,953; planned unmet next 4 wk 0 (planned)
[compliance] approved=True violations=[] warnings=[]
[safety] approved=True failures=[]
[safety] authorisation issued for plan 0d1bbb6f5d1f12a4 (day 184)
[execution gateway] committed plan 0d1bbb6f5d1f12a4 from day 184; executed {'stock_mult': [1.0083, 1.0702, 1.0161, 1.0, 1.0, 1.0005], 'share': [1.0, 1.0, 1.0, 1.0, 0.0528, 0.1198, 0.8273, 0.5003, 0.4997]}
[audit:template] recommendation: executed plan 0d1bbb6f5d1f12a4: stock multipliers [1.03, 1.28, 1.06, 1.0, 1.0, 1.0]
```

### 4. New observation that changes an existing plan

Network test-00031, decision day 240; selection: event-driven (unscheduled) re-plan replaced the plan in force.  
Route: `monitor -> coordinator -> diagnose -> coordinator -> forecast -> coordinator -> scenarios -> coordinator -> plan -> compliance -> safety -> execute -> audit`; tool calls 9; latency 5.38 s

```
[monitoring] alert 26 '[supplier allocation notice] MFR-US-01 has placed fentanyl on allocation.' -> allocation; node=MFR-US-01 candidates=['MFR-US-01'] ambiguous=False status=confirmed (observed day 236)
[monitoring] inventory_discrepancy  {'planned_total': 181800.28078377203, 'observed_total': 248134.80532579296, 'rel_gap': 0.36487580908039013, 'weeks_after_plan': 4, 'plan': '3b37605e13944f11', 'warning': 'planned improvement is not an executed improvement'}
[coordinator:rule] -> diagnose  (new disruption evidence / scheduled review: diagnose the current state); allowed=['diagnose', 'forecast', 'audit', 'end']
[diagnosis] active=['MFR-EU-00', 'MFR-IN-02'] inactive_links=[] unresolved_reports=0; MFR-EU-00 unknown active=True observed_loss=0.7892 est_loss=0.946(piml) residual_q50=125.0d; MFR-IN-02 regulatory_action active=True observed_loss=0.8253 est_loss=0.7942(piml) residual_q50=214.0d
[coordinator:rule] -> forecast  (reassess supplier risk (trigger)); allowed=['forecast', 'audit', 'end']
[forecasting] Phase 3 F30 top [('MFR-US-01', 0.031), ('MFR-EU-03', 0.026), ('API-IN-01', 0.013)]; high_risk=[]; max|dF30|=0.0039; excluded_active=['MFR-EU-00', 'MFR-IN-02']
[coordinator:rule] -> scenarios  (material risk / evidence change: update scenarios); allowed=['scenarios', 'audit', 'end']
[scenario] 63 scenarios (3 diagnosis branches), exp. availability loss 0.3485, change vs plan in force 0.0288; top S_NONE|b1 w=0.4075
[coordinator:rule] -> plan  (material scenario change / evidence / scheduled re-plan); allowed=['plan', 'audit', 'end']
[planning] LP status 0 attempt 1: m=[1.0, 1.81, 1.77, 1.04, 1.0, 1.0] expected cost 34,882,116; planned unmet next 4 wk 0 (planned)
[compliance] approved=True violations=[] warnings=[]
[safety] approved=True failures=[]
[safety] authorisation issued for plan 2f27a42b6d87c4f4 (day 240)
[execution gateway] committed plan 2f27a42b6d87c4f4 from day 240; executed {'stock_mult': [1.0, 1.727, 1.4825, 1.0089, 1.0, 1.0], 'share': [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.7116, 0.2884]}
[audit:template] recommendation: executed plan 2f27a42b6d87c4f4: stock multipliers [1.0, 1.81, 1.77, 1.04, 1.0, 1.0]
```

### 5. Ambiguous alert requiring investigation

Network test-00031, decision day 282; selection: ambiguous entity -> coordinator routed to entity resolution.  
Route: `monitor -> coordinator -> diagnose -> coordinator -> forecast -> coordinator -> audit`; tool calls 7; latency 2.72 s

```
[monitoring] alert 27 '[supplier notification] site EU-00 reports a batch deviation under investigation.' -> quality_deviation; node=MFR-EU-00 candidates=['MFR-EU-00'] ambiguous=False status=uncertain (observed day 278)
[monitoring] alert 28 '[supplier allocation notice] EU plant #3 has placed insulin glargine on allocation.' -> allocation; node=MFR-EU-03 candidates=['MFR-EU-03'] ambiguous=True status=uncertain (observed day 279)
[coordinator:rule] -> diagnose  (entity resolution for ambiguous alerts [28]); allowed=['diagnose', 'forecast', 'audit', 'end']
[diagnosis] entity resolution alert 28: candidates ['MFR-EU-03'] -> MFR-EU-03 (deterministic_elimination, conf 0.9)
[diagnosis] active=['MFR-EU-00', 'MFR-IN-02'] inactive_links=[] unresolved_reports=0; MFR-EU-00 unknown active=True observed_loss=0.0 est_loss=0.8898(piml) residual_q50=83.0d; MFR-IN-02 regulatory_action active=True observed_loss=0.7158 est_loss=0.8753(piml) residual_q50=220.0d
[coordinator:rule] -> forecast  (reassess supplier risk (early warnings)); allowed=['forecast', 'audit', 'end']
[forecasting] Phase 3 F30 top [('MFR-EU-03', 0.029), ('MFR-US-01', 0.017), ('API-IN-01', 0.015)]; high_risk=[]; max|dF30|=0.0034; excluded_active=['MFR-EU-00', 'MFR-IN-02']
[coordinator:rule] -> audit  (risk change not material - no scenario update); allowed=['scenarios', 'audit', 'end']
[audit:template] recommendation: no new plan executed - the plan in force continues
```

### 6. Invalid plan rejected by compliance, then a compliant re-plan

Network test-00031, decision day 184; selection: an out-of-network allocation (product 0 at an unapproved site) injected into the first plan proposal.  
Route: `monitor -> coordinator -> diagnose -> coordinator -> forecast -> coordinator -> scenarios -> coordinator -> plan -> compliance -> coordinator -> plan -> compliance -> safety -> execute -> audit`; tool calls 14; latency 6.35 s

```
[monitoring] alert 20 '[FDA warning letter] CGMP violations at IN plant #2; corrective actions required.' -> warning_letter; node=MFR-IN-02 candidates=['MFR-IN-02'] ambiguous=True status=uncertain (observed day 160)
[monitoring] alert 21 '[unverified report] Possible api constraint at MFR-IN-02.' -> api_constraint; node=MFR-IN-02 candidates=['MFR-IN-02'] ambiguous=False status=uncertain (observed day 165)
[monitoring] alert 22 '[supplier notification] Supply from MFR-IN-02 affected (regulatory action).' -> regulatory_action; node=MFR-IN-02 candidates=['MFR-IN-02'] ambiguous=False status=confirmed (observed day 176)
[monitoring] alert 23 '[unverified report] Possible api constraint at API maker IN-00.' -> api_constraint; node=API-IN-00 candidates=['API-IN-00'] ambiguous=False status=uncertain (observed day 181)
[coordinator:rule] -> diagnose  (entity resolution for ambiguous alerts [20]); allowed=['diagnose', 'forecast', 'audit', 'end']
[diagnosis] entity resolution alert 20: candidates ['MFR-IN-02'] -> MFR-IN-02 (deterministic_elimination, conf 0.9)
[diagnosis] active=['MFR-EU-00', 'MFR-IN-02'] inactive_links=[] unresolved_reports=0; MFR-EU-00 unknown active=True observed_loss=0.4034 est_loss=0.386(piml) residual_q50=181.0d; MFR-IN-02 regulatory_action active=True observed_loss=0.0 est_loss=0.2065(piml) residual_q50=246.0d
[coordinator:rule] -> forecast  (reassess supplier risk (trigger)); allowed=['forecast', 'audit', 'end']
[forecasting] Phase 3 F30 top [('MFR-EU-03', 0.029), ('MFR-US-01', 0.025), ('API-IN-00', 0.014)]; high_risk=[]; max|dF30|=None; excluded_active=['MFR-EU-00', 'MFR-IN-02']
[coordinator:rule] -> scenarios  (material risk / evidence change: update scenarios); allowed=['scenarios', 'audit', 'end']
[scenario] 63 scenarios (3 diagnosis branches), exp. availability loss 0.1249, change vs plan in force None; top S_NONE|b1 w=0.43
[coordinator:rule] -> plan  (material scenario change / evidence / scheduled re-plan); allowed=['plan', 'audit', 'end']
[planning] LP status 0 attempt 1: m=[1.03, 1.28, 1.06, 1.0, 1.0, 1.0] expected cost 47,320,953; planned unmet next 4 wk 0 (planned); extra proposals [{'product': 0, 'site': 'MFR-US-01', 'share': 0.3}]
[compliance] approved=False violations=['R1_approved_source: not an approved source; capable sterile_injectable line (tech transfer ~60 d) but qualification is not executable in the v1 simulator'] warnings=[]
[coordinator:rule] -> plan  (re-plan with the compliance rejections as constraints); allowed=['plan', 'audit', 'end']
[planning] LP status 0 attempt 2: m=[1.03, 1.28, 1.06, 1.0, 1.0, 1.0] expected cost 47,320,953; planned unmet next 4 wk 0 (planned)
[compliance] approved=True violations=[] warnings=[]
[safety] approved=True failures=[]
[safety] authorisation issued for plan 0d1bbb6f5d1f12a4 (day 184)
[execution gateway] committed plan 0d1bbb6f5d1f12a4 from day 184; executed {'stock_mult': [1.0083, 1.0702, 1.0161, 1.0, 1.0, 1.0005], 'share': [1.0, 1.0, 1.0, 1.0, 0.0528, 0.1198, 0.8273, 0.5003, 0.4997]}
[audit:template] recommendation: executed plan 0d1bbb6f5d1f12a4: stock multipliers [1.03, 1.28, 1.06, 1.0, 1.0, 1.0]
```
