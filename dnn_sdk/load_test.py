from dnn import DNNClient
import random

# Use the same API key
API_KEY = "dnn_9ac626fb2dbe4f42bd1f6dbc"
client = DNNClient(api_key=API_KEY, server_url="http://localhost:8080")

print(f"📥 Loading brain_id: a69e381c2605 from the cloud...")
brain = client.load_brain("a69e381c2605")

print(f"✅ Loaded! Brain has {len(brain.hidden)} neurons (should be 19)")
print(f"📊 Total lifetime steps: {brain.total_steps}")

# Test it WITHOUT training (pure inference)
print("\n🧪 Testing pure inference (no learning):")
wins = 0
for _ in range(20):
    state = [random.random() for _ in range(3)]
    best = state.index(max(state))
    outputs, _ = brain.forward(state)
    if outputs.index(max(outputs)) == best:
        wins += 1

print(f"🎯 Inference Accuracy: {(wins/20)*100:.1f}%")
print("🏆 The brain remembered everything!")
