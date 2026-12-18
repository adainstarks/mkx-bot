# Online session launcher. The bot plays
# v2r only: the memory net, one copy frozen at the start, in every match.
# = start_takeover_1215c.ps1's options with the get-up timing on every knockdown (--predict-time-share 1.0, live since
# 12-16 01:03) and the far jump-in gate left out (online 12-15/16: on +0.55 net a game minute, off +0.60, 40 runs each),
# plus what was built and proven on Hamilton since his 12-16 session (all off by default in train.py):
#   --late-overhead on: stand from the first frame of every move the recordings saw labelled overhead and never low
#     (Ninjutsu Scorpion's f+2 reads mid until 2-4 frames before it hits).
#   --string-guard on: inside his strings, the stance for the next hit comes from what followed that move in the
#     recordings (Ninjutsu's b+3,2,f+2: the label shows too late to stand).
#   --effect-guard on: stand through the window of hits that come from something his move leaves behind (Stunt Double
#     Johnny Cage's EX Rising Elbow shadow at 50-54 frames: crouch guard hit 27 of 27; Tremor's rock showers).
#   --wait-guard on: keep block up in the wait after a pick while he is still busy (Jacqui's Air Ground Smash got
#     through the gap 12 of 43 times).
#   --air-low on: Jacqui's air Ground Smash is a low from its first frame, and Ermac's Hover landing (the tormentor's
#     only hit through a held guard after the never-thrown moves went in: standing guard hit 86 of 129 landings).
#   --armor-guard on: block his armoured EX specials instead of pressing into them (pressed: hit 41%).
#   --stomp-stuff on: answer Bo' Rai Cho's Sumo Stomp with a takedown / spear / jump, not the teleport (hit 93%).
#   --corner-flip 0.5: after it knocks him down with its back to its own wall, jump over him on a coin per knockdown
#     (his Raiden complaint: it stayed in its corner), only when his get-up timing leaves 30+ frames (12-16: the
#     package A/B's corner coins scored flip +1.46 a knockdown, stay +10.93, and a sweep gives 24 at most, so it
#     stays and presses in nearly every case).
#   --rush-guard on: block instead of pressing into his rush moves while they come (Scorpion's teleport: pressed into,
#     hit 93% of 1,084; held, blocked 81%).
#   --exact-late-hits on: the exact punish waits for the later hits of the 812 moves the recordings saw land a hit
#     after a blocked one (Bo' Rai Cho's f+1 and Tumble Kicks, Mileena's EX Sai shots and EX Ball Roll; Hamilton
#     12-16, 25 opponents, ~490 game minutes an arm: later hits after a blockstun 172 -> 6, life lost to them
#     11.95 -> 0.29; net a game minute level, +0.005 +- 0.040).
#   --throw-guard on: no new attack press into his throw's start-up, block held until it ends (online 12-04..12-16:
#     none of 154 such presses stuffed a throw; an attack registered within 10 frames before a grab lost the escape
#     16 of 18 times, none in the 30 frames before: escaped 48 of 58).
# The tormentor on Hamilton (every attack of every fighter, all 100 roster entries, then every jump attack): blocked
# 11,992 and 613 contacts with 0 overheads and 0 lows hitting a held guard; then the moves it had never thrown (stance
# follow-ups, Triborg's specials, air staff and dive kicks; 22 fighter-variations): 2,419 blocked, 1 hit (Ermac's Hover).
#   --fbc-b3 1.0 --fbc-b3-gate 10 --fbc-b3-hold 5 --fbc-b3-after fullguard (added 12-17 06:4x UTC): after a blocked
#     b+3 that leaves him close and in blockstun, the fireball-run FBC, with the guard held until 24 calm frames
#     have passed (his delayed press beat a 3-frame guard 7 of 18). Hamilton A/B 1216_2221..1217_06 (whole roster,
#     99 opponents, ~180 fights an arm): a blocked b+3 cost -0.009 a bar with it (58) and -0.020 without (99);
#     net a minute -0.016 +- 0.016 (one b+3 every ~11 game minutes cannot move that; it did not lose).
#   --gun-guard on (added 12-17 07:3x UTC): while Jacqui's machine gun (Full Auto) is out 150+ away, no teleport,
#     back walk, back dash, run or Hell Fire is picked (and no dodge teleport) until its 4 bullets are out (run is let
#     through then). Hamilton zoner copies (a scripted gun spammer, tapped guns 0-3 frames apart), 1217_0645..0711,
#     ~50 game minutes an arm: damage taken 0.316 -> 0.171 bars a minute, bullet hits 3.15 -> 0.62 bars, damage share
#     87.4% -> 93.3%. It only ever applies against her gun.
#   --gun-tele on (added 12-17 08:5x UTC): the first frame the bot is free with her machine gun 55+ frames in, 150+
#     away, it teleports (the dodge's R_tele route), once a gun: it hits her as she starts her next gun. Stops for the
#     match once she has blocked 2 or more and at least as many as it hit. Zoner copies 1217_0755..0845 (gun guard in both arms, ~105 game minutes an arm):
#     damage taken 0.211 -> 0.019 bars a minute (every run 0.01-0.04, against 0.02-0.65 without), share 91.7% -> 99.2%,
#     time 300+ away 12% -> 4%; 34 of 36 hit. Only against her gun; people who stop chaining guns can block it.
#   --tele-table on (added 12-17 09:0x UTC): no teleport, EX teleport or R_tele pick 250+ away while he is in one of
#     the 22 moves in data/moves/tele_table.json (the far teleport lost to them and did worse than guarding on the
#     copies 12-14..12-17: Ermac's hover, Kung Jin's arrows, Tanya's teleport and flips, Sub-Zero's EX clone, Kung
#     Lao's hat orbit, ...). A/B on copies 6-7, the 26 matchups with those moves, 1217_0639..0858, ~340 game minutes
#     an arm: net +0.931 -> +1.045 bars a minute (+0.114 +- 0.063), damage taken 0.578 -> 0.511, better on 14 of 26.
# Hidden factor per match (data/ab/v2r_1216.json): the throw escape pressed one frame earlier (arm esc2) or as before
# (base). The poke rule stays out (Hamilton 12-16 against the Bo' Rai Cho exploiter: off +0.165 a minute, on -0.013).
# 12-17: crossed over both arms, the FBC read (fr: --fbc-read on in half the matches, shuffled pairs inside each arm;
# the FBC finisher throws 3 in 4 when he holds block). The copies could not judge it (the level-19 CPU escaped 88% of
# its throws; online the throw on a blocker landed 8 of 8). After sessions: tools/analysis/fbc_read_ab.py.
# 12-17 ~18:xx CST (his "Wakeup ex takedown", "Yeah", "Test it too"): the wake-up takedown, --slide on --slide-spots
#   getup --slide-wake-share 0.5. At each get-up of the bot a coin decides whether the 12-11 takedown read may look:
#   the motion goes in during the get-up and the takedown (EX when it is worth it) comes out on the first free frame;
#   it holds off when his hit lands first. Its EX keeps the 2-bar breaker reserve (3 bars, or any bar when closing).
#   12-11 copies: at get-ups 269 EX / 39 plain, EX hit 201, hit first 40. After sessions: tools/analysis/wake_td_ab.py
#   (rule in the file, written before any online fight: off if it loses, else every get-up).
# Runs stay tagged online_nf. Output also goes to data\copies\takeover_console_1216a.out.
Set-Location C:\Users\adain\mkx-bot
$out = "C:\Users\adain\mkx-bot\data\copies\takeover_console_1216a.out"
Write-Host "Waiting for your game (MK10 from Steam). The bot starts by itself once it is up."
# MKX does not start from Steam while copies run. A first Play can leave an MK10 up for a moment; that
# closes the copies, and the takeover 5 s later finds no Steam game. So: close the copies at the first sight of the
# player's game, then wait until it has stayed up for 10 s (Play pressed again) before the bot starts.
while (-not (Get-CimInstance Win32_Process -Filter "Name='MK10.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine -notmatch 'nostartupmovies' })) { Start-Sleep -Seconds 2 }
Write-Host "Game found. Closing the training copies first (standing rule: nothing else runs during his online session)."
& "$PSScriptRoot\stop_copies_for_online.ps1" 2>&1 | Tee-Object -FilePath $out -Append
Write-Host "Copies closed. If your game closed, press Play again: the bot starts once it has stayed up for 10 s."
$up = 0
while ($up -lt 5) { if (Get-CimInstance Win32_Process -Filter "Name='MK10.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine -notmatch 'nostartupmovies' }) { $up++ } else { $up = 0 }; Start-Sleep -Seconds 2 }
Write-Host "Starting the bot in 5 s (hand over with L3+R3 or F8 as usual)."
Start-Sleep -Seconds 5
& "C:\Program Files\Python312\python.exe" -u tools\takeover.py --name online_nf --ab data/ab/v2r_1216.json --per-match -- --online-fix --wake-guard --zoner-range on --ex-aura on --closeout on --crouch-highs on --clone-rule on --late-guard on --low-air-crouch on --throw-hold on --jump-gate on --punish-exact on --whiff-exact on --air-read on --value-gate on --predict-punish --punish-routes on --td-block on --predict-time --predict-time-share 1.0 --jumpb-wall on --fbc-block 0.86 --fbc-combo 1.0 --fbc-b3 1.0 --fbc-b3-gate 10 --fbc-b3-hold 5 --fbc-b3-after fullguard --gun-guard on --gun-tele on --tele-table on --low-convert on --late-overhead on --string-guard on --armor-guard on --effect-guard on --wait-guard on --air-low on --stomp-stuff on --corner-flip 0.5 --rush-guard on --throw-guard on --exact-late-hits on --slide on --slide-spots getup --slide-wake-share 0.5 2>&1 | Tee-Object -FilePath $out -Append
