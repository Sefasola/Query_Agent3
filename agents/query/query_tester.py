import sys, os
# Proje kökünü PYTHONPATH'e ekle
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from agents.query.query import query_agent_process

def run():
    try:
        print("Starting Query Agent Test")
        question = "KVKK hangi kişi ve kurumlara uygulanır?"
        msg = query_agent_process(question=question)
        print(msg.content)

        out_path = os.path.join("data", "query_data", "run_a2a.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(msg.content)
    except Exception as e:
        print("Test Failed:", e)
    finally:
        print("Query Agent Test Ended")

if __name__ == "__main__":
    run()
