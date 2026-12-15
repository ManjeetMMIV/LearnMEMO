# MemLayer: 3-minute demo script

**Setup (before you start):** run `.\run.ps1` (Windows) or `./run.sh`. When the browser opens, user
`demo_story` is selected in the sidebar. The seeded story: Aarav lived in Mumbai and worked as a data
analyst at Finlytics, corrected his sister's name from Priya to Riya, then moved to Pune for an ML
engineer job at Quantiva. All of it went through the real extraction and reconciliation pipeline.

Timings are a guide; total about 3 minutes.

---

## 1. Chat: memory in action (0:00–0:40)

Open the **Chat** tab.

1. Type: **`Where do I live and where do I work?`**
   - The answer says **Pune** and **Quantiva**, not Mumbai or Finlytics.
   - Open **Memories used** under the reply: only current facts were retrieved, each with its score
     (similarity, recency, importance, keywords).
   - *Say:* "Raw-message RAG would hand the model both cities. MemLayer only passes what is true now."
2. Type: **`Where did I live before Pune?`**
   - The answer is **Mumbai**. Questions about the past also pull in superseded memories, labelled with
     the dates they were valid.

## 2. Watch a supersede happen live (0:40–1:10)

3. Type: **`I've switched from VS Code to Neovim for all my coding.`**
   - Open **Memory changes** under the reply: a **SUPERSEDE** badge shows `preferred_editor`
     changing from VS Code to Neovim.
   - *Say:* "Same slot, new value: the old memory is superseded, not overwritten and not left
     active."

## 3. Inspector: history, edit, delete (1:10–2:00)

Open the **Inspector** tab.

4. Turn on **Show inactive (superseded/deleted/archived)**. Mumbai, Finlytics, data analyst, Priya
   and VS Code now appear as `superseded`.
5. In **Inspect memory**, pick the active **home_city = pune** memory. The **History Timeline** on
   the right shows ADD with the LLM's reason. Pick the superseded **mumbai** one: ADD, then
   SUPERSEDE, with the date it stopped being true.
6. Edit: change the Pune memory's value to **`Baner, Pune`**, then **Save edits**. An **EDIT** event
   appears (actor `user`), and the memory is re-embedded.
7. Delete: pick **`The user has a long commute.`**, then **Soft delete**. It moves to `deleted` with a
   DELETE event. Nothing is lost silently.
8. Honest limitation (optional, 10 s): **`Priya lives in Bengaluru`** is still active. The name
   correction superseded the *relationship* but doesn't yet cascade into other facts that mention
   her. It's on the roadmap.

## 4. Decay: forgetting trivia (2:00–2:25)

9. Open **Decay: archive stale trivia (simulate time)**. Leave **Dry run** on and click **Run decay**:
   the table shows the blue-whale trivia (from September) below the threshold, while preferences
   and biographical facts don't decay at all.
10. Untick **Dry run** and run it again. The trivia is now `archived` (not deleted), drops out of
    recall, and can be brought back with **Restore from archive**.

## 5. Benchmark (2:25–2:45)

11. Open the **Benchmark** tab: the latest report, comparing memlayer with the no-supersession
    ablation, raw-turn RAG, full history and no memory.
    - *Say:* "Supersession is what keeps stale answers at 0% and abstention at 100%. On these short
      conversations raw RAG is still slightly more accurate overall, and we say so in the README.
      The trade-off is ingest cost versus a smaller, cleaner context."

## 6. Export (2:45–3:00)

12. Back in **Inspector**, open **Namespace: stats, export / import, delete**: counts by status,
    then **Download export (JSON)**, a versioned file with memories and their full history.
    Soft-deleted memories are left out by default, so forgotten data doesn't leak.
    *Optional:* create a new user in the sidebar, upload the file under **Import**, and the copy has
    the same memories and history.

---

**If something goes wrong**
- *API offline* in the sidebar: check `api.err.log`, then re-run the script.
- *The LLM chose a different slot* (e.g. no SUPERSEDE badge in step 3): show the Inspector history
  instead. Every decision is logged with its reason.
- To reset the demo user, stop the script and run it again (seeding recreates `demo_story`).
