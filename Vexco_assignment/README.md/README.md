# Vexoo Labs AI Engineer Assignment

**Author:** [Your Name]  
**Date:** [Current Date]  
**Assignment:** Document Ingestion System + GSM8K Training + Reasoning Adapter

---

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [System Requirements](#system-requirements)
3. [Installation](#installation)
4. [Part 1: Document Ingestion System](#part-1-document-ingestion-system)
5. [Part 2: GSM8K Model Training](#part-2-gsm8k-model-training)
6. [Bonus: Reasoning-Aware Adapter](#bonus-reasoning-aware-adapter)
7. [Running Complete Suite](#running-complete-suite)
8. [Project Structure](#project-structure)
9. [Configuration](#configuration)
10. [Troubleshooting](#troubleshooting)
11. [Performance Metrics](#performance-metrics)
12. [Design Decisions](#design-decisions)
13. [Limitations & Future Work](#limitations--future-work)
14. [License](#license)

---

## Project Overview

This assignment implements three main components:

### Part 1: Document Ingestion System
- **2-page sliding window** strategy for document chunking
- **4-layer Knowledge Pyramid** (Raw Text → Summary → Category → Keywords)
- **Multi-level retrieval** using semantic similarity (fuzzy matching + embeddings)

### Part 2: GSM8K Reasoning Model
- **LLaMA 3.2 1B** fine-tuned on 3000 GSM8K samples
- **LoRA** (Low-Rank Adaptation) for parameter-efficient fine-tuning
- **Exact match evaluation** on 1000 test samples

### Bonus: Reasoning-Aware Adapter
- **Dynamic query classification** (Math, Legal, Code, Scientific, General)
- **Pluggable reasoning modules** with confidence scoring
- **Router-based architecture** for extensibility

---

## System Requirements

### Hardware Requirements
| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | 4 cores | 8+ cores |
| **RAM** | 8 GB | 16+ GB |
| **GPU (Training)** | - | 8+ GB VRAM (T4/V100/A100) |
| **Storage** | 10 GB | 20+ GB |

### Software Requirements
- **Python:** 3.9 or higher
- **Operating System:** Linux, macOS, or Windows (WSL2 recommended)

### Dependencies