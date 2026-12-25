# Held-out test evaluation

Each method was evaluated once on test. Logistic regression and random forest use Phase 4 train-only fitted estimators with frozen settings and thresholds; the rule threshold is also frozen from validation. No settings, thresholds, features, or models were changed using test results. Candidate-gated false negatives include blocking misses.

| Matcher | Threshold | Predictions | True pairs | TP | FP | FN | Blocking misses | Precision | Recall | F1 | F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exact-name | exact equality | 20 | 197 | 5 | 15 | 192 | 0 | 0.2500 | 0.0254 | 0.0461 | 0.0903 |
| rule baseline | 0.830079 | 120 | 197 | 49 | 71 | 148 | 2 | 0.4083 | 0.2487 | 0.3091 | 0.3619 |
| logistic_regression | 0.871949 | 185 | 197 | 107 | 78 | 90 | 2 | 0.5784 | 0.5431 | 0.5602 | 0.5710 |
| random_forest | 0.832858 | 156 | 197 | 98 | 58 | 99 | 2 | 0.6282 | 0.4975 | 0.5552 | 0.5968 |

## Frozen model settings

- Logistic regression: `{'C': 1.0}`, threshold `0.871949`.
- Random forest: `{'max_depth': None, 'min_samples_leaf': 5}`, 150 trees, balanced class weights, threshold `0.832858`.
- Rule baseline threshold: `0.830079`.

## Test error examples

Up to ten real pairs of each error type per matcher are listed; IDs and catalog titles are preserved.

### False Positive

| Matcher | Error source | Amazon ID | Google ID | Amazon title | Google title |
|---|---|---|---|---|---|
| exact-name | exact-name comparison | b00004wi4b | http://www.google.com/base/feeds/snippets/12764063569426395567 | startopia | startopia |
| exact-name | exact-name comparison | b000068xo6 | http://www.google.com/base/feeds/snippets/13369356481632433699 | season ticket football 2003 | season ticket football 2003 |
| exact-name | exact-name comparison | b0000691kc | http://www.google.com/base/feeds/snippets/10510400604129253122 | cluefinders 3rd grade adventures: mystery of mathra | cluefinders 3rd grade adventures: mystery of mathra |
| exact-name | exact-name comparison | b00006jk50 | http://www.google.com/base/feeds/snippets/11179585669816570240 | ultimate pinball (jewel case) | ultimate pinball |
| exact-name | exact-name comparison | b0002664gq | http://www.google.com/base/feeds/snippets/11869606589747761538 | crayola first ladies costume maker | crayola first ladies costume maker |
| exact-name | exact-name comparison | b0003517ls | http://www.google.com/base/feeds/snippets/11976142486373245711 | quickstart pc cleaner xp | quickstart pc cleaner xp |
| exact-name | exact-name comparison | b00083grii | http://www.google.com/base/feeds/snippets/13276293278980872969 | quickstart photo montage studio | quickstart photo montage studio |
| exact-name | exact-name comparison | b0009gd0km | http://www.google.com/base/feeds/snippets/14916162814320983138 | ibm viavoice advanced v.10 | ibm(r) viavoice(r) advanced edition 10 |
| exact-name | exact-name comparison | b000b45pkk | http://www.google.com/base/feeds/snippets/9803504071402999218 | zipmagic personal edition | zipmagic personal edition |
| exact-name | exact-name comparison | b000eplmpi | http://www.google.com/base/feeds/snippets/16636453310983363393 | printmaster gold v 17.0 | printmaster(r) gold 17 |
| rule baseline | candidate classification | b00004wi4b | http://www.google.com/base/feeds/snippets/12764063569426395567 | startopia | startopia |
| rule baseline | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/10901373095934236651 | punch! master landscape & home design | punch software 25100 punch! master landscape and home design |
| rule baseline | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/11265957088683077055 | punch! master landscape & home design | punch software 25100 punch! master landscape and home design |
| rule baseline | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/2519306436830554150 | punch! master landscape & home design | punch software 25100 punch! master landscape and home design |
| rule baseline | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/4968803125750101769 | punch! master landscape & home design | punch software master landscape professional & home design v 10.0 |
| rule baseline | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/10496277297966281940 | punch! 5 in 1 home design | punch software 20100 punch! 5 in 1 home design |
| rule baseline | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/11023384475486845617 | punch! 5 in 1 home design | punch software 20100 punch! 5 in 1 home design |
| rule baseline | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/14941513108998426217 | punch! 5 in 1 home design | punch software 20100 punch! 5 in 1 home design |
| rule baseline | candidate classification | b000067fdw | http://www.google.com/base/feeds/snippets/1759747759895818218 | world of warcraft | world of warcraft burning crusade |
| rule baseline | candidate classification | b000068xo6 | http://www.google.com/base/feeds/snippets/13369356481632433699 | season ticket football 2003 | season ticket football 2003 |
| logistic_regression | candidate classification | b00004s4xy | http://www.google.com/base/feeds/snippets/13157892297025795204 | suretrak project manager 3.0 | 1-57408-058-x suretrak project manager - ( v. 3.0 ) - complete package - 1 user - cd - win |
| logistic_regression | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/10901373095934236651 | punch! master landscape & home design | punch software 25100 punch! master landscape and home design |
| logistic_regression | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/11265957088683077055 | punch! master landscape & home design | punch software 25100 punch! master landscape and home design |
| logistic_regression | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/15756558104583624199 | punch! master landscape & home design | punch software 25100 - punch! master landscape & home design - architectural - 1 user(s) - pc |
| logistic_regression | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/2519306436830554150 | punch! master landscape & home design | punch software 25100 punch! master landscape and home design |
| logistic_regression | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/4968803125750101769 | punch! master landscape & home design | punch software master landscape professional & home design v 10.0 |
| logistic_regression | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/7997047825469627962 | punch! master landscape & home design | punch software 85100 - punch!master landscape pro v10 and home design |
| logistic_regression | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/10496277297966281940 | punch! 5 in 1 home design | punch software 20100 punch! 5 in 1 home design |
| logistic_regression | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/11023384475486845617 | punch! 5 in 1 home design | punch software 20100 punch! 5 in 1 home design |
| logistic_regression | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/12887907273707855570 | punch! 5 in 1 home design | 20100 punch! 5 in 1 home design - complete package - 1 user - cd - win - english |
| random_forest | candidate classification | b00004s4xy | http://www.google.com/base/feeds/snippets/13157892297025795204 | suretrak project manager 3.0 | 1-57408-058-x suretrak project manager - ( v. 3.0 ) - complete package - 1 user - cd - win |
| random_forest | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/10901373095934236651 | punch! master landscape & home design | punch software 25100 punch! master landscape and home design |
| random_forest | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/11265957088683077055 | punch! master landscape & home design | punch software 25100 punch! master landscape and home design |
| random_forest | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/15756558104583624199 | punch! master landscape & home design | punch software 25100 - punch! master landscape & home design - architectural - 1 user(s) - pc |
| random_forest | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/2519306436830554150 | punch! master landscape & home design | punch software 25100 punch! master landscape and home design |
| random_forest | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/4968803125750101769 | punch! master landscape & home design | punch software master landscape professional & home design v 10.0 |
| random_forest | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/7997047825469627962 | punch! master landscape & home design | punch software 85100 - punch!master landscape pro v10 and home design |
| random_forest | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/10496277297966281940 | punch! 5 in 1 home design | punch software 20100 punch! 5 in 1 home design |
| random_forest | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/11023384475486845617 | punch! 5 in 1 home design | punch software 20100 punch! 5 in 1 home design |
| random_forest | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/12887907273707855570 | punch! 5 in 1 home design | 20100 punch! 5 in 1 home design - complete package - 1 user - cd - win - english |

### False Negative

| Matcher | Error source | Amazon ID | Google ID | Amazon title | Google title |
|---|---|---|---|---|---|
| exact-name | exact-name comparison | 1931102953 | http://www.google.com/base/feeds/snippets/12729065138733783657 | instant immersion american sign language win/mac | american sign language |
| exact-name | exact-name comparison | b00004nhn7 | http://www.google.com/base/feeds/snippets/18434385825570199468 | services for netware 5.0 | microsoft windows services for netware - ( v. 5.0 ) - complete package |
| exact-name | exact-name comparison | b000051sgq | http://www.google.com/base/feeds/snippets/17588771746186862436 | emedia blues guitar legends | emedia music corp emedia blues guitar legends |
| exact-name | exact-name comparison | b00005atxo | http://www.google.com/base/feeds/snippets/11430069725574750424 | watchguard serverlock manager (100 servers) | serverlock manager - 100 servers |
| exact-name | exact-name comparison | b00005auzh | http://www.google.com/base/feeds/snippets/17640225934406949646 | cook'n cd recipe cards | dvo enterprises inc. cookn cd recipe cards |
| exact-name | exact-name comparison | b00005aycg | http://www.google.com/base/feeds/snippets/14590739388057248882 | punch! master landscape & home design | punch software 26100 punch! master landscape and home design (small box) |
| exact-name | exact-name comparison | b00005aycg | http://www.google.com/base/feeds/snippets/16171315423038143989 | punch! master landscape & home design | punch software 26100 punch! master landscape and home design (small box) |
| exact-name | exact-name comparison | b00005aycg | http://www.google.com/base/feeds/snippets/3987149121723701537 | punch! master landscape & home design | punch software 26100 - punch! master landscape & home design - architectural - 1 user(s) - pc |
| exact-name | exact-name comparison | b00005aycg | http://www.google.com/base/feeds/snippets/5506083081141279166 | punch! master landscape & home design | punch software 26100 punch! master landscape and home design (small box) |
| exact-name | exact-name comparison | b000063v0z | http://www.google.com/base/feeds/snippets/3325089562849958903 | punch! 5 in 1 home design | punch software 24100 - punch! 5 in 1 home design - complete product - architectural - 1 user - complete productcomplete productstandard - pc |
| rule baseline | candidate classification | 1931102953 | http://www.google.com/base/feeds/snippets/12729065138733783657 | instant immersion american sign language win/mac | american sign language |
| rule baseline | candidate classification | b00004nhn7 | http://www.google.com/base/feeds/snippets/18434385825570199468 | services for netware 5.0 | microsoft windows services for netware - ( v. 5.0 ) - complete package |
| rule baseline | candidate classification | b00005atxo | http://www.google.com/base/feeds/snippets/11430069725574750424 | watchguard serverlock manager (100 servers) | serverlock manager - 100 servers |
| rule baseline | candidate classification | b00005auzh | http://www.google.com/base/feeds/snippets/17640225934406949646 | cook'n cd recipe cards | dvo enterprises inc. cookn cd recipe cards |
| rule baseline | candidate classification | b00005aycg | http://www.google.com/base/feeds/snippets/3987149121723701537 | punch! master landscape & home design | punch software 26100 - punch! master landscape & home design - architectural - 1 user(s) - pc |
| rule baseline | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/3325089562849958903 | punch! 5 in 1 home design | punch software 24100 - punch! 5 in 1 home design - complete product - architectural - 1 user - complete productcomplete productstandard - pc |
| rule baseline | candidate classification | b00006hvvo | http://www.google.com/base/feeds/snippets/3409784122469217433 | upg sgms 1000 incremental node | sonicwall gms 1000n-incremental lic upg |
| rule baseline | candidate classification | b00006hvvo | http://www.google.com/base/feeds/snippets/9687887699930800156 | upg sgms 1000 incremental node | sonicwall gms 1000 upgrade |
| rule baseline | candidate classification | b00007e8d4 | http://www.google.com/base/feeds/snippets/16959392076941739015 | multiplication and division grades 3-4 | school zone interactive multiplication & division 3-4 on track software |
| rule baseline | candidate classification | b0000azk3v | http://www.google.com/base/feeds/snippets/5449819493015414043 | extensis smartscale 1-user ( pxe-11433 ) | onone software pxe-11433 pxl smartscale elect 1-user english mac/win |
| logistic_regression | candidate classification | b00005atxo | http://www.google.com/base/feeds/snippets/11430069725574750424 | watchguard serverlock manager (100 servers) | serverlock manager - 100 servers |
| logistic_regression | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/3325089562849958903 | punch! 5 in 1 home design | punch software 24100 - punch! 5 in 1 home design - complete product - architectural - 1 user - complete productcomplete productstandard - pc |
| logistic_regression | candidate classification | b00006hvvo | http://www.google.com/base/feeds/snippets/3409784122469217433 | upg sgms 1000 incremental node | sonicwall gms 1000n-incremental lic upg |
| logistic_regression | candidate classification | b00006hvvo | http://www.google.com/base/feeds/snippets/9687887699930800156 | upg sgms 1000 incremental node | sonicwall gms 1000 upgrade |
| logistic_regression | candidate classification | b000070ilx | http://www.google.com/base/feeds/snippets/13036666023758000710 | detto move2mac usb | detto move2mac usb kit (to move data from pc to ma |
| logistic_regression | candidate classification | b00007e8d4 | http://www.google.com/base/feeds/snippets/16959392076941739015 | multiplication and division grades 3-4 | school zone interactive multiplication & division 3-4 on track software |
| logistic_regression | candidate classification | b00009apna | http://www.google.com/base/feeds/snippets/3435680088823178198 | the printshop 20 professional publisher | printshop 20 pro publisher |
| logistic_regression | candidate classification | b0000azk3v | http://www.google.com/base/feeds/snippets/5449819493015414043 | extensis smartscale 1-user ( pxe-11433 ) | onone software pxe-11433 pxl smartscale elect 1-user english mac/win |
| logistic_regression | candidate classification | b0000azk3v | http://www.google.com/base/feeds/snippets/8506958797516287357 | extensis smartscale 1-user ( pxe-11433 ) | onone software pxe-11433 pxl smartscale elect 1-user english mac/win |
| logistic_regression | candidate classification | b0000c4m1w | http://www.google.com/base/feeds/snippets/17149576701498164512 | emedia piano and keyboard method volume 1 | emedia music corp emedia piano & keyboard method |
| random_forest | candidate classification | b00005atxo | http://www.google.com/base/feeds/snippets/11430069725574750424 | watchguard serverlock manager (100 servers) | serverlock manager - 100 servers |
| random_forest | candidate classification | b000063v0z | http://www.google.com/base/feeds/snippets/3325089562849958903 | punch! 5 in 1 home design | punch software 24100 - punch! 5 in 1 home design - complete product - architectural - 1 user - complete productcomplete productstandard - pc |
| random_forest | candidate classification | b00006hvvo | http://www.google.com/base/feeds/snippets/3409784122469217433 | upg sgms 1000 incremental node | sonicwall gms 1000n-incremental lic upg |
| random_forest | candidate classification | b00006hvvo | http://www.google.com/base/feeds/snippets/9687887699930800156 | upg sgms 1000 incremental node | sonicwall gms 1000 upgrade |
| random_forest | candidate classification | b000070ilx | http://www.google.com/base/feeds/snippets/13036666023758000710 | detto move2mac usb | detto move2mac usb kit (to move data from pc to ma |
| random_forest | candidate classification | b00007e8d4 | http://www.google.com/base/feeds/snippets/16959392076941739015 | multiplication and division grades 3-4 | school zone interactive multiplication & division 3-4 on track software |
| random_forest | candidate classification | b00009apna | http://www.google.com/base/feeds/snippets/3435680088823178198 | the printshop 20 professional publisher | printshop 20 pro publisher |
| random_forest | candidate classification | b0000azk3v | http://www.google.com/base/feeds/snippets/5449819493015414043 | extensis smartscale 1-user ( pxe-11433 ) | onone software pxe-11433 pxl smartscale elect 1-user english mac/win |
| random_forest | candidate classification | b0000azk3v | http://www.google.com/base/feeds/snippets/8506958797516287357 | extensis smartscale 1-user ( pxe-11433 ) | onone software pxe-11433 pxl smartscale elect 1-user english mac/win |
| random_forest | candidate classification | b0000c4m1w | http://www.google.com/base/feeds/snippets/17149576701498164512 | emedia piano and keyboard method volume 1 | emedia music corp emedia piano & keyboard method |
