"""Insert the interpolating decoder (interp_method.tex, interp_resultsec.tex) into encoder_method.tex.
python insert_interp.py            -> writes encoder_method_interptest.tex only
python insert_interp.py --apply    -> backs up and changes encoder_method.tex and references.bib
Every old text has to occur exactly once; otherwise nothing is written."""
import sys, shutil, os
SRC, TEST, BAK = "encoder_method.tex", "encoder_method_interptest.tex", "encoder_method_before_interp_2026-12-23.tex"
tex = open(SRC, encoding="utf-8").read()
part = lambda f: "\n".join(l for l in open(f, encoding="utf-8").read().split("\n") if not l.startswith("%")).strip() + "\n\n"
OLD_ABS = tex.split("\\begin{abstract}\n")[1].split("\n\\end{abstract}")[0]
NEW_ABS = (
 r"Datasets of structural analysis differ in the quantities they report, in which are inputs and which are results, and in where on the mesh each is defined. "
 r"We propose an encoder--decoder that accepts any combination of quantities on any mesh and returns any of them at a position. "
 r"Every quantity, from a support or a load to a response, is a channel of nodal values with a Boolean mask. "
 r"A shared tokenizer reads a value and the scale of its channel, but no name; name, state and a random tag are added afterwards. "
 r"Attention merges the channels of each node into one node token, and a cross-attention decoder returns a requested channel and its scale. "
 r"The model has 0.84 million parameters and is trained on seven public datasets with 727 to 211,588 nodes. "
 r"The median relative $L_2$ error over \ResNch{} channels at encoded nodes is $\ResMedianOraclePct\%$ with the channel scale of the input and $\ResMedianPct\%$ with the decoded scale; it rises to $\ResModeBothPct\%$ without the names. "
 r"At nodes that are not encoded, a small network that mixes polynomial fits through decoded neighbor values lowers the mean relative $L_1$ error, with the scale of the input, from $\IntMeanOld\%$ to $\RlMix\%$, and to $\RlMixLevBody\%$ with two rules that need no training; with these rules, one polynomial without a network reaches $\RlPolyLevBody\%$. "
 r"On the elasticity benchmark of the Ariadne tokenizer, a variant trained on it has errors of $0.54\%$ and $0.93\%$ at encoded nodes, against $1.24\%$ and $3.82\%$ for Ariadne, which compresses the data where our tokens expand them. "
 r"The processor that maps inputs to unknown responses is left to future work.")
R = [
 # preamble
 (r"\begin{document}", "\\input{interp_results.tex}\n\\input{olbc_interp_results.tex}\n\\begin{document}"),
 # abstract
 (OLD_ABS, NEW_ABS),
 # highlights (at most 5, at most 85 characters each)
 ("\\item A value tokenizer reads values only; names and states enter as embeddings.\n\\item The channels of each node are merged into one token, invariant to their order.",
  "\\item Values are tokenized without names and merged per node, invariant to their order."),
 ("\\item Compared with the Ariadne tokenizer on its own elasticity benchmark.",
  "\\item Polynomial fits of decoded values cut the error at nodes that were not encoded.\n\\item Compared with the Ariadne tokenizer on its own elasticity benchmark."),
 # contributions
 ("which returns the value of a channel at the queried position and the scale of the channel.\n",
  "which returns the value of a channel at the queried position and the scale of the channel.\n"
  r"\item \textit{An interpolating decoder for positions that were not encoded}, whose network reads the decoded values and the relative positions of the encoded neighbors, but no node token and no name: it sets the shares of several polynomial fits and a correction. One such network, trained on top of the frozen model, serves all seven datasets; for the elasticity benchmark it is trained anew." "\n"),
 (r"We claim this combination, not its parts.",
  r"We claim this combination, not its parts. The same holds for the interpolating decoder, which we add for positions that were not encoded. Polynomials of different degree combined by weights that depend on the data \cite{dumbser2017cweno}, a network that corrects the coefficients of such a scheme \cite{stevens2020wenonn} and corrections learned from the residuals at the observed points \cite{ding2023hint} are known; we have not found them applied to the values of a trained decoder."),
 (r"including the cases in which the present training fails (channels without names, positions between the encoded nodes), and",
  r"including channels without names, on which the present training fails, and positions that were not encoded, and"),
 # Sec. 2.4
 (r"does not interpolate: at nodes that are left out of the input the error is large (Table~\ref{tab:limits}).",
  r"does not interpolate: at nodes that are left out of the input the error is large (Table~\ref{tab:limits}). Section~\ref{sec:interp} adds a decoder for these positions."),
 (r"in this work, however, the queries of the training are placed at encoded nodes,",
  r"in the training of Section~\ref{sec:training}, however, the queries are placed at encoded nodes,"),
 # new method subsection before Implementation
 (r"\subsection{Implementation and cost}\label{sec:impl}",
  part("interp_method.tex") + "% ----------------------------------------------------------------------\n" + r"\subsection{Implementation and cost}\label{sec:impl}"),
 # Sec. 3.2
 (r"the channels are queried at these nodes, so that the decoder has to interpolate.",
  r"the channels are queried at these nodes, so that the decoder has to interpolate; Section~\ref{sec:heldout} repeats this case with the interpolating decoder."),
 # Limits
 (r"but this model was not trained for them, and whether training alone removes the two limits is not shown here; Section~\ref{sec:discussion} returns to them.",
  r"but this model was not trained for them. For positions that were not encoded, the interpolating decoder removes most of the loss (Section~\ref{sec:heldout}); whether training removes the loss without names is not shown here (Section~\ref{sec:discussion})."),
 # new results subsection before Ariadne
 (r"\subsection{Comparison with Ariadne}\label{sec:ariadne}",
  part("interp_resultsec.tex") + "% ----------------------------------------------------------------------\n" + r"\subsection{Comparison with Ariadne}\label{sec:ariadne}"),
 # comparison with Ariadne: control with a random encoder, interpolating decoder
 (r"These short runs are not comparable with the rows of Table~\ref{tab:ariadne}.",
  r"With the encoder kept at its random initialization and only the decoder trained for the same $6{,}000$ updates, the errors of the last of these runs become $90.7\,\%$ and $87.8\,\%$: the low error at encoded nodes depends on the training of the encoder and is not reached by the decoder alone. These short runs are not comparable with the rows of Table~\ref{tab:ariadne}."),
 (r"The comparison has four limits. First,", part("olbc_interp_sec.tex") + r"The comparison with Ariadne has four limits. First,"),
 # Discussion
 (r"Queries at held-out nodes during training, and a decoder that reads the nearest node tokens with their relative positions, are the two remedies we see. On the elasticity benchmark,",
  r"We see two kinds of remedy. The first is a read-out that interpolates decoded values: the interpolating decoder of Section~\ref{sec:interp} leaves the trained model as it is and brings the mean relative $L_1$ error on the seven datasets from $\IntMeanOld\%$ to $\RlMixLevBody\%$ (Table~\ref{tab:heldout}); a polynomial fit with the same stored levels and the same search in one body, but without a network, reaches $\RlPolyLevBody\%$. The second changes the decoder and its training: queries at held-out nodes during training, and a decoder that reads the nearest node tokens with their relative positions, as in the mesh-agnostic solver MAgNet \cite{boussif2022magnet}. On the elasticity benchmark,"),
 (r"On the seven datasets the two remedies are not yet tested.",
  r"On the seven datasets, a first model with the two changes, trained for $30{,}000$ steps instead of $100{,}000$ and evaluated on at most 30 items per dataset instead of 200, has, with the input scale, a median relative $L_2$ error of $4.6\%$ over the channels at nodes left out of the input, against $14.6\%$ for the model of Section~\ref{sec:recon}, and is worse at the encoded nodes ($3.0\%$ against $2.2\%$). With the decoded scale, this advantage almost disappears: the median at the nodes left out is $18.7\%$ for this first model and $19.1\%$ for the model of Section~\ref{sec:recon}, because the first model decodes the scale less accurately. The two runs differ in length and in the items, so that this is an indication, not a comparison."),
 # Conclusions
 (r"below Ariadne ($1.24\,\%$ and $3.82\,\%$), with node tokens that are larger than the data where Ariadne compresses.",
  r"below Ariadne ($1.24\,\%$ and $3.82\,\%$), with node tokens that are larger than the data where Ariadne compresses. At the half of the nodes that is not encoded, the median error over 24 test samples of each set is $\OiBothMedL\%$ and $\OiBothMedR\%$ with the interpolating decoder trained on this benchmark, against $\OiAriMedL\%$ and $\OiAriMedR\%$ for Ariadne. This setting favors our model, because Ariadne was not trained on random halves of the nodes and has only about half of its usual tokens there."),
 (r"and at nodes that are not encoded $\ResModeOffPct\%$: the architecture admits both cases, but the present training does not cover them.",
  r"and at nodes that are not encoded $\ResModeOffPct\%$: the architecture admits both cases, but the present training does not cover them. For the second case, an interpolating decoder of 0.22 million parameters, which mixes polynomial fits through the decoded values of the encoded neighbors and is trained on top of the frozen model, lowers the mean relative $L_1$ error from $\IntMeanOld\%$ to $\RlMixLevBody\%$; at the encoded nodes it is $\RlEncLev\%$. Most of this gain needs no training: it comes from interpolating the decoded values, from storing the levels of channels that take only a few values, and from searching neighbors in one body only. A polynomial of degree two with the same rules reaches $\RlPolyLevBody\%$; what the network adds to it is mostly at the label of the supports."),
]
for old, new in R:
    n = tex.count(old)
    if n != 1: sys.exit(f"found {n} times, nothing written: {old[:90]}")
    tex = tex.replace(old, new)
if "--apply" in sys.argv:
    if os.path.exists(BAK): sys.exit("backup exists, already applied?")
    shutil.copy2(SRC, BAK); shutil.copy2("references.bib", "references_before_interp_2026-12-23.bib")
    open(SRC, "w", encoding="utf-8", newline="\n").write(tex)
    bib = open("references.bib", encoding="utf-8").read()
    if "lancaster1981mls" not in bib:
        open("references.bib", "a", encoding="utf-8", newline="\n").write("\n" + open("interp_refs.bib", encoding="utf-8").read())
    print("applied", len(R), "replacements; backup", BAK)
else:
    open(TEST, "w", encoding="utf-8", newline="\n").write(tex.replace(r"\bibliography{references}", r"\bibliography{references,interp_refs}"))
    print("wrote", TEST, len(R), "replacements")
