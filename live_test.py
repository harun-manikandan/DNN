import random
from brain import CapableEngine, SupabaseClient

def main():
    print("\033[95m" + "="*60)
    print("🧠 LIVE ON-THE-FLY ADAPTATION TEST")
    print("   Using: CapableEngine (Supervised Learning)")
    print("="*60 + "\033[0m\n")
    
    supabase = SupabaseClient("https://czfsnqidrmmsiprzaktx.supabase.co", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImN6ZnNucWlkcm1tc2lwcnpha3R4Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTY5ODYzODAsImV4cCI6MjExMjU2MjM4MH0.4jBvhvRSd3iHg7OzL6u0TgPenhNzC_U1U4P3SCsrk_o")
    brain = CapableEngine(state_size=3, num_actions=3, supabase=supabase)
    
    if brain.load():
        print(f"📥 Loaded brain v{brain.version-1} from cloud\n")
    else:
        print("🆕 Starting fresh\n")
    
    print("🎮 PHASE 1: Learning to pick the HIGHEST number...")
    wins = 0
    for ep in range(80):
        state = [random.random() for _ in range(3)]
        best_idx = state.index(max(state))
        action = brain.choose_action(state, epsilon=max(0.05, 0.2 - ep * 0.002))
        
        reward = 1.0 if action == best_idx else -1.0
        grew = brain.learn_instant(state, action, reward, state, True)
        if reward > 0: wins += 1
        
        if (ep + 1) % 20 == 0:
            print(f"  Ep {ep+1:2d} | Win Rate: {(wins/(ep+1))*100:5.1f}% | Neurons: {len(brain.hidden):2d}{'🌱 GREW!' if grew else ''}")
    
    print("\n⚠️ PHASE 2: REALITY SHIFT! Now rewarded for LOWEST number.\n")
    
    wins2 = 0
    for ep in range(80, 120):
        state = [random.random() for _ in range(3)]
        worst_idx = state.index(min(state))
        action = brain.choose_action(state, epsilon=0.1)
        
        reward = 1.0 if action == worst_idx else -1.0
        grew = brain.learn_instant(state, action, reward, state, True)
        if reward > 0: wins2 += 1
        
        if (ep + 1) % 10 == 0:
            print(f"  Ep {ep+1:2d} | New Rule Win Rate: {(wins2/(ep-79))*100:5.1f}% | Neurons: {len(brain.hidden):2d}{'🌱 GREW!' if grew else ''}")
    
    print("\n☁️ Syncing to cloud...")
    brain.sync()
    
    print("\n" + "="*60)
    print("🏆 FINAL RESULTS")
    print("="*60)
    print(f"📊 Phase 1 (Highest): {(wins/80)*100:.1f}%")
    print(f"📊 Phase 2 (Lowest):  {(wins2/40)*100:.1f}%")
    print(f"🧠 Brain Size: {len(brain.hidden)} neurons")
    
    if (wins/80) > 0.75 and (wins2/40) > 0.65:
        print("\n\033[92m✅ SUCCESS: Engine is CAPABLE!\033[0m")
    else:
        print("\n\033[93m⚠️  Engine needs more capability.\033[0m")

if __name__ == "__main__":
    main()
