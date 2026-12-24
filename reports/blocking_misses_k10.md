# True matches missed by k=10 blocking

Misses are true pairs not present in the split-filtered candidates. TF-IDF ranks use the Phase 1 name character n-gram method and Google-ID tie-break; likely reasons are descriptive, not blocking changes.

The two train pairs below have near-zero name similarity and no normalized tokens in common. They are possible ground-truth label errors only; the mapping is unchanged and neither pair is reclassified.

| Split | Amazon name | Google name | TF-IDF rank | Similarity | Likely reason |
|---|---|---|---:|---:|---|
| train | punch 5 in 1 home design | punch software 20100 - punch! home design - complete product - architectural - 1 user - complete productcomplete productstandard - english - pc | 51 | 0.264 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | punch! professional home design | punch software 14100 - punch! home design suite professional - architectural - 1 user(s) - pc | 12 | 0.541 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | punch! professional home design suite | punch software 35100 - punch! home design suite professional - complete product - architectural - standard - 1 user(s) - complete product - pc | 14 | 0.489 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | microsoft windows terminal server 2003 client additional license for users- 5 user | win 2003 ter svr cal 5pk microsoft r19-00846 | 69 | 0.214 | Some words overlap, but the full names differ enough to rank below the top ten. |
| train | adobe after effects professional 6.5 upgrade from standard to professional | adobe software 22070152 after effects 6.5 pbupgrd | 16 | 0.375 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | quickbooks premier non-profit edition 2005 | intuit inc 284216 qckbks prem nonprofit ed 2005 | 27 | 0.348 | Some words overlap, but the full names differ enough to rank below the top ten. |
| train | adobe photoshop cs2 (mac) [old version] | adobe systems inc 13102124 adobe photoshop cs 2 mac os x v.10.2.8 to 10.3 | 24 | 0.404 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | language lab german | topics entertainment 40206 - instant immersion german lab (software/audiobook/workbook) - win 98 me 2000 xp/mac os 9 or x | 14 | 0.184 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | spy sweeper [lb] | webroot software inc 66210 - spy sweeper (mass merchant) (win 98 me 2000 xp) | 12 | 0.377 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | art (dvd) (pc & mac) | fogware hyb art dvd | 358 | 0.056 | Some words overlap, but the full names differ enough to rank below the top ten. |
| train | sudoku unlimited + crossword addict 2cd set | global software publ na sudoku | 20 | 0.158 | Some words overlap, but the full names differ enough to rank below the top ten. |
| train | iplaymusic beginner guitar lessons for the mac and ipod | wingnuts 2: raina's revenge | 3084 | 0.005 | Possible label error: names have near-zero similarity and no normalized tokens in common. |
| train | aquazone bass edition | allume checkit system performance suite | 2224 | 0.003 | Possible label error: names have near-zero similarity and no normalized tokens in common. |
| train | quickbooks point-of-sale basic 6.0 | qb pos 6.0 basic software | 54 | 0.199 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | microsoft office small business 2007 full version | microsoft w87-02380 office sbe 2007 win32 | 37 | 0.302 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | professional training for vegas 7 and dvd architect 4 sw | vegas7 + dvd upgrade | 74 | 0.156 | No normalized tokens overlap; wording or abbreviation differences lower the name score. |
| train | microsoft office small business 2007 | microsoft w87-02380 office sbe 2007 win32 | 43 | 0.320 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| train | professional home design suite platinum | punch software pro platinum v 12.0 | 11 | 0.440 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| validation | microsoft office student and teacher edition 2004 macintosh | microsoft microsoft office 2004 software suite - mac - education apple & mac software | 12 | 0.463 | Names are fairly similar, but competing Google records ranked ahead under the top-ten cap. |
| validation | motu digital performer 5 digital audio software (mac only) | motu dp5 software music production software | 28 | 0.177 | Some words overlap, but the full names differ enough to rank below the top ten. |
| validation | quickbooks point-of-sale pro with hardware bundle 6.0 | qb pos 6.0 pro solution hw/sw | 142 | 0.141 | Some words overlap, but the full names differ enough to rank below the top ten. |
| validation | quickbooks premier manufacturer and wholesale edition 2007 | intuit inc 299529 qb prem mfg & whlesle 07 (intuit inc 299529) | 219 | 0.066 | No normalized tokens overlap; wording or abbreviation differences lower the name score. |
| validation | monopoly platinum edition | encore software 11580 - monopoly with bonus risk - win 98 me 2000 xp | 12 | 0.302 | Some words overlap, but the full names differ enough to rank below the top ten. |
