Next version of the UCAE explainer film, prepared 2026-12-23. NOT rendered yet.
21 scenes, 164 narration cues, 18 lessons (new: rope = positional encoding basics; interp, interp2 = interpolating decoder of paper Sec. 2.6), 31 min 56 s (1916.4 s).
narration2.flac is the assembled narration that passed the hearing check on 2026-12-23 (all 164 cues; hear_all.txt lists what the recogniser heard differently: number spelling and homophones only).
The page build (output/artifact_ucae/build_page.py) still reads ../src (the previous film, 19 min 10 s, 15 clips); do not copy these files into ../src
before the new clips exist. Lessons without a clip are shown with pictures (STILLS in build_page.py, site/stills/<id>/).
To finish: in a working folder that holds these files plus data.js .. data5.js, eng.js, sc0..sc5.js, node_modules/katex and the TTS venv (see ../src):
  1. python speak2.py with the TTS venv python (clips are cached by text; a new synthesis is a new random draw: run hear_all.py on the new cues)
  2. RENDER_WORKERS=2 python all5.py        (whole film into seg5/, some hours at idle priority; ask the user first)
  3. python lessons.py 30 l5 posters        (18 clips)   and   python enc5.py <crf> <outdir> <height>   (whole film, must stay under 32 MiB: 32 min needs a lower height or a higher crf)
  4. chk5.py, aud5.py ; copy the results to ../site and the sources to ../src ; rebuild and test the page ; update the artifact (remove stills/)
data6.js comes from export6.py (CPU; reads experiments/ucae_v1/interp_head, checks itself against figs/assets/ip_info.json).
