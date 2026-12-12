from dnn import DNNClient

API_KEY = input("Enter your API key: ").strip()
client = DNNClient(api_key=API_KEY, server_url="http://localhost:8080")
print(f"✅ Authenticated as {client.user_id}")
print(f"📊 Quota remaining: {client.quota_remaining} steps\n")

brain = client.create_brain(input_size=3, output_size=3)
print("🧠 Created fresh DNN brain")

import random
wins = 0
for step in range(50):
    state = [random.random() for _ in range(3)]
    best = state.index(max(state))
    outputs, _ = brain.forward(state)
    if outputs.index(max(outputs)) == best:
        wins += 1
    brain.learn(state, best)

print(f"📈 After 50 steps: {(wins/50)*100:.1f}% accuracy")
print(f"🧠 Brain has {len(brain.hidden)} neurons")

result = client.save_brain(brain)
print(f"💾 Saved to cloud as brain_id: {result['brain_id']}")

usage = client.usage()
print(f"📊 Total steps used: {usage['steps_used']}/{usage['quota']}")
