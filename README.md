# 🧠 DNN (Dynamic Neural Network) SDK

**DNN is the first API-first, cloud-synced, and cryptographically secured neuroplastic SDK designed for indie developers.**  
**Organization:** [hynaweb](https://hynaweb.vercel.app) 

**Version:** 1.0.0-Beta  

---

## 📖 About
DNN is a cloud-native, neuroplastic machine learning SDK designed for edge computing and real-time adaptation. Unlike traditional static deep learning models that require offline batch training and fixed architectures, the DNN engine dynamically alters its network topology in real-time. 

It utilizes **constructive neurogenesis** to spawn new neurons during high-error states and **synaptic pruning** to eliminate redundant pathways, resulting in a self-optimizing AI model.

**Built entirely in pure Python. No PyTorch. No TensorFlow. Zero external ML dependencies.**

---

## ✨ Core Features

- **Constructive Neurogenesis:** Automatically clones and mutates neurons when prediction confidence drops below a defined threshold ($P < 0.3$).
- **Synaptic Pruning:** Excises neurons contributing less than 1% to the final output to prevent unbounded memory growth.
- **Pure Python Math:** Custom implementations of ReLU, Softmax, Cross-Entropy Loss, and an Adam-style adaptive learning rate optimizer.
- **Secure Brain Storage:** Utilizes Shamir’s Secret Sharing (SSS) over Galois Field $GF(257)$ to cryptographically split and secure neural weights.
- **RESTful API:** Simple, quota-managed HTTP endpoints for training, saving, and retrieving neural states.

---

## 🏗️ Architecture

- **Frontend:** Hosted on Netlify (Static HTML/CSS/JS).
- **Backend API:** Hosted on Render (Python/Flask RESTful API).
- **CI/CD:** Automated deployments via GitHub Webhooks.
- **Uptime:** Polls `/health` every 5 minutes to prevent cold-start latency on free-tier hosting.

---

## 🚀 API Documentation

**Base URL:** 
- Production: `https://api.hynaweb.ai`
- Staging: `https://dnn-94of.onrender.com`

### Endpoints

| Method | Endpoint | Description | Payload / Params |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | System status check for uptime monitors. | None |
| `POST` | `/signup` | Registers a new user and generates an API key. | `{"email": "string"}` |
| `GET` | `/validate` | Verifies API key validity and remaining quota. | Header: `Authorization: Bearer <key>` |
| `GET` | `/usage` | Retrieves current cycle usage statistics. | Header: `Authorization: Bearer <key>` |
| `POST` | `/brain` | Persists a trained neural network state to the cloud. | Header + `{"brain": {...}}` |
| `GET` | `/brain/<id>`| Retrieves a specific neural network state. | Header + Path Param: `id` |

### Quotas
Users are allocated **1,000 learning steps** per 30-day cycle on the free tier. Requests exceeding this quota return a `403 Forbidden` status.

---

## 🛠️ Local Development

1. Clone the repository:
```bash
   git clone https://github.com/harun-sket/dnn-sdk.git
   cd dnn-sdk
```
2. Install dependencies:
```bash
   pip install -r requirements.txt
```
3. Run the Flask server locally:
```bash
   python app.py
   # Or for production-like concurrency:
   gunicorn app:app
```

---

## 🔭 Roadmap

- [x] **Phase 1:** Core Neuroplastic Engine & REST API (Current)
- [ ] **Phase 2:** Supabase (PostgreSQL) integration for persistent brain storage across server restarts.
- [ ] **Phase 3:** Double DQN (Target Networks) for non-stationary environments.
- [ ] **Phase 4:** Release of the `pip install dnn` package to PyPI.

---

## 🤝 Contributing & Changelog
We are actively working on our documentation. If you are interested in contributing, please open an Issue or reach out to the HYNAWEB team!

- In **Actions → Preview changelog**, select **Run workflow**. Choose a preview label and a Git ref (`HEAD` by default), then check the job log for the proposed Markdown.
- Publishing a GitHub Release, including a prerelease, uses its tag and release notes to open a changelog pull request against `main`. Review the generated Markdown, edit it if needed, and merge it when ready.
- Enable **Allow GitHub Actions to create and approve pull requests** under **Settings → Actions → General → Workflow permissions**.

Changelogs are generated without an AI provider or API key using [changelog-bot](https://github.com/necoz-oss/changelog-bot).

---

## 📄 License

100% all rights reserved © hynaweb

---

*Built with 🐯☁️ by the HYNAWEB Engineering Team.*
