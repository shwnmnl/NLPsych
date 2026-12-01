# Discover and inspect topic structure

Topic solutions are exploratory saved objects tied to a representation, reducer, clustering configuration, and aligned source documents.

## Guided example: Explore patterns in open-ended responses

You have 300 reviewed responses and a saved representation. You want to explore recurring themes, not claim a fixed population taxonomy.

1. Open Structure, choose Find topics, and pick the saved representation under Which texts?. Check the number of texts shown before fitting.
2. Leave How small can a topic be? on Find it for me. NLPsych tries about six smallest-topic sizes under three random seeds, then fits the middle of the range whose topics agree most across seeds and leave the fewest responses out. Every size it tried stays visible on the result page. Choose Set it myself if you already have a size in mind.
3. Keep UMAP (the default, under Change settings) for the reduction step unless you have a reason to prefer PCA. NLPsych will not silently swap reducers. Tick Check stability afterwards to refit with other seeds or resampled data and see which topics come back.
4. Click Find topics. The solution is saved and its page opens with the answer first. Begin with topic sizes, unassigned responses, typical terms, and representative responses.
5. Click a topic to see it on the document map and read its responses, strongest fit first. Name a topic only after reading both strong and borderline members; NLPsych never names topics for you.
6. Other views (top terms per topic, topic relationships, a similarity heatmap, the topic hierarchy, term ranks, and a document view) are in the View menu, and Make another view builds one.

> **What this establishes:** You have one reproducible exploratory solution. Save and compare plausible alternatives rather than repeatedly tuning until one picture looks persuasive.

## Defaults and the smallest topic size

- The smallest topic size is the main decision: smaller values give more, narrower topics and more unassigned responses become topics; larger values merge them. By default it is 2% of the documents, kept between 5 and 50. That is a starting point, not an optimum.
- Find it for me compares candidate sizes before fitting. Seed agreement (adjusted Rand index; Hubert & Arabie, 1985) near 1 means the same solution appears regardless of the random start; a range of topic counts means it depends on the seed.
- Shortlisted sizes are those no other size clearly beats: better on one criterion (agreement, coherence, cluster validity, unassigned share) and no worse on any, beyond small tie margins. Choose among them by reading their topics.
- Automatic coherence scores agree only loosely with human judgments (Hoyle et al., 2021), so no number replaces reading representative responses.
- Topic words come from c-TF-IDF on one joined document per topic (Grootendorst, 2022). Every word is eligible, so a topic's distinctive words are kept; common English stop words are removed unless the text is in another language.
- Clustering uses HDBSCAN (Campello, Moulavi, & Sander, 2013; McInnes, Healy, & Astels, 2017) on a UMAP reduction of the embeddings. Responses that fit no topic stay unassigned rather than being forced into one.

## Fit a topic solution

1. Choose Find topics and a saved representation, and confirm that the number of texts is sufficient.
2. Let NLPsych find the smallest topic size, or set it yourself. Reducer and clustering settings are under Change settings; runtime requirements are checked without silently substituting another method.
3. Find topics fits and saves the solution, then opens its page: the answer, the topics, Is it robust?, the other sizes tried, a methods paragraph, and the full record with diagnostics.
4. Use Save topic membership as variables when later analyses, such as Modeling, need the topics.

## Compare and validate alternatives

Compare two solutions matches the same responses across two saved solutions and says which topics stay, merge, or split; neither is refit. A stability check (after fitting, or from a solution's page) refits with other seeds or resampled data. Stability checks distinguish rerun failure, incomplete coverage, unmatched topics, membership agreement, and global stability. Coherence, silhouette, persistence, and lexical diversity describe different properties; none is a single test of topic validity (Lau, Newman, & Baldwin, 2014).

> [!WARNING]
> **Exploratory boundary.** A coherent or stable topic is not automatically a psychological construct. Topic labels remain researcher annotations, and a stable subset does not imply that the entire solution is stable.

<details>
<summary>Archive behavior</summary>

Saved figures and assignments remain available after project restoration. Some model-dependent new plots require the in-memory fitted BERTopic object and therefore cannot be regenerated after an archive reopen; the viewer reports this limitation rather than fabricating a substitute.

</details>

## References and further reading

- [Structure discovery and validation](../methods/structure.md)
- [Lau, Newman, & Baldwin (2014): topic coherence](https://aclanthology.org/E14-1056/)
- [Grootendorst (2022): BERTopic](https://arxiv.org/abs/2203.05794)
- [Campello, Moulavi, & Sander (2013): HDBSCAN](https://doi.org/10.1007/978-3-642-37456-2_14)
- [Hoyle et al. (2021): limits of automated coherence](https://arxiv.org/abs/2107.02173)
- [Moulavi et al. (2014): density-based cluster validity](https://doi.org/10.1137/1.9781611973440.96)
