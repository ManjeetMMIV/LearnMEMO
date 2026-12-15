---
title: MemLayer
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Memory layer for AI agents, with supersession and recall
---

# MemLayer demo

A memory layer for AI agents. It extracts durable facts from chat, stores them per user,
recalls them for each question, and supersedes outdated facts while keeping their history.

- **Chat**: talk to an agent that remembers you across sessions.
- **Inspector**: view, edit, delete, restore and export memories, with full history.
- **Benchmark**: results from the 30-conversation recall benchmark.

The `demo_story` user is seeded on startup. Chat runs on Groq's free tier and embeddings on
OpenRouter, so replies can fail for a while when a free quota runs out. Data is stored in the container and resets when the Space
restarts.

Source: https://github.com/ManjeetMMIV/LearnMEMO
