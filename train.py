import sys
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--train', action='store_true', help='Run batch training')
parser.add_argument('--live', action='store_true', help='Test real-time, on-the-fly learning')
args = parser.parse_args()

if args.train:
    print("🧠 Starting batch training...")
    dataset = dnn.read_file("data.csv")
    for cycle in range(1, 4):
        engine.process_batch(dataset, cycle_num=cycle)
        engine.prune()
    sync(engine)
    print("🎉 Training complete!")

elif args.live:
    print("\n⚡ TESTING PURE ON-THE-FLY LEARNING ⚡\n")
    
    # 1. Show it knows the basics
    print("1. Testing known pattern:")
    dnn.observe_and_learn(engine, [0.1, 0.1, 0.5], target=1.0)
    
    # 2. Throw a massive curveball (The AI will be wrong, then instantly fix itself)
    print("\n2. Throwing a curveball (Deliberately contradicting its current knowledge):")
    dnn.observe_and_learn(engine, [0.1, 0.1, 0.5], target=0.0) 
    
    # 3. Test it AGAIN immediately to prove the weights permanently shifted
    print("\n3. Testing the EXACT SAME input again (Proving permanent weight shift):")
    dnn.observe_and_learn(engine, [0.1, 0.1, 0.5], target=0.0)
    
    # 4. A totally new, unseen scenario
    print("\n4. Totally new, unseen scenario:")
    dnn.observe_and_learn(engine, [0.95, 0.95, 0.2], target=0.0)
    
    print("\n🚀 On-the-fly learning complete. Brain updated in real-time.")

else:
    print("Usage: ./dnn train.py --live")
