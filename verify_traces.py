import os
import re
import json
import types
import time
from fastapi.testclient import TestClient
import app as my_app

client = TestClient(my_app.app)

def parse_trace_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
        
    user_prompts = []
    user_blocks = re.findall(r"\*\*User\*\*\s*\n\s*>\s*(.*?)\n", content)
    for p in user_blocks:
        user_prompts.append(p.strip())
        
    if not user_prompts:
        parts = content.split("**User**")
        for part in parts[1:]:
            lines = part.strip().split("\n")
            for line in lines:
                if line.strip().startswith(">"):
                    user_prompts.append(line.replace(">", "").strip())
                    break

    tables = re.findall(r"(\|\s*\d+\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|.*?\|\s*<([^>]+?)>)", content)
    
    expected_recs = []
    seen = set()
    for row, name, tt, keys, url in tables:
        name = name.strip()
        url = url.strip()
        key = (name, url)
        if key not in seen:
            seen.add(key)
            expected_recs.append({
                "name": name,
                "url": url,
                "test_type": tt.strip()
            })
            
    turns = content.split("### Turn ")
    last_turn_content = turns[-1] if len(turns) > 1 else content
    last_table_matches = re.findall(r"\|\s*\d+\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|.*?\|\s*<([^>]+?)>", last_turn_content)
    
    final_expected = []
    for name, tt, keys, url in last_table_matches:
        final_expected.append({
            "name": name.strip(),
            "url": url.strip(),
            "test_type": tt.strip()
        })
        
    return user_prompts, final_expected

def run_mock_replay(user_prompts, expected_recs):
    messages = []
    response = None
    
    for i, prompt in enumerate(user_prompts):
        messages.append({"role": "user", "content": prompt})
        
        is_final_turn = (i == len(user_prompts) - 1)
        
        mock_recommendations = []
        if is_final_turn:
            for rec in expected_recs:
                mock_recommendations.append({
                    "name": rec["name"],
                    "url": rec["url"]
                })
        
        mock_gemini_json = {
            "reply": f"Here is reply for turn {i+1}.",
            "recommendations": mock_recommendations,
            "end_of_conversation": is_final_turn
        }
        
        class MockResponse:
            def __init__(self, text):
                self.text = text
                
        def mock_generate_content(*args, **kwargs):
            return MockResponse(json.dumps(mock_gemini_json))
            
        my_app.client = types.SimpleNamespace()
        my_app.client.models = types.SimpleNamespace()
        my_app.client.models.generate_content = mock_generate_content
        
        payload = {"messages": messages}
        resp = client.post("/chat", json=payload)
        assert resp.status_code == 200, f"Error status: {resp.status_code}"
        
        data = resp.json()
        
        assert "reply" in data
        assert "recommendations" in data
        assert "end_of_conversation" in data
        
        messages.append({"role": "assistant", "content": data["reply"]})
        response = data
        
    rec_urls = [r["url"] for r in response["recommendations"]]
    expected_urls = [r["url"] for r in expected_recs]
    
    def norm_url(u):
        return u.strip().rstrip("/").lower()
        
    norm_rec_urls = [norm_url(u) for u in rec_urls]
    norm_expected_urls = [norm_url(u) for u in expected_urls]
    
    matches = sum(1 for u in norm_rec_urls if u in norm_expected_urls)
    recall = matches / len(norm_expected_urls) if norm_expected_urls else 1.0
    return recall, response["end_of_conversation"]

def run_real_replay(user_prompts, expected_recs):
    messages = []
    response = None
    
    for i, prompt in enumerate(user_prompts):
        messages.append({"role": "user", "content": prompt})
        
        time.sleep(2.0)
        
        payload = {"messages": messages}
        resp = client.post("/chat", json=payload)
        if resp.status_code != 200:
            print(f"      API Error {resp.status_code}: {resp.text}")
            return 0.0, False
            
        data = resp.json()
        messages.append({"role": "assistant", "content": data["reply"]})
        response = data
        
        print(f"      Turn {i+1}: User: '{prompt[:45]}...' -> Agent: '{data['reply'].splitlines()[0][:50]}...'")
        print(f"        Recs returned: {len(data['recommendations'])}, End: {data['end_of_conversation']}")
        
    rec_urls = [r["url"] for r in response["recommendations"]]
    expected_urls = [r["url"] for r in expected_recs]
    
    def norm_url(u):
        return u.strip().rstrip("/").lower()
        
    norm_rec_urls = [norm_url(u) for u in rec_urls]
    norm_expected_urls = [norm_url(u) for u in expected_urls]
    
    matches = sum(1 for u in norm_rec_urls if u in norm_expected_urls)
    recall = matches / len(norm_expected_urls) if norm_expected_urls else 1.0
    return recall, response["end_of_conversation"]

def main():
    trace_dir = "sample_conversations/GenAI_SampleConversations"
    files = [f"C{i}.md" for i in range(1, 11)]
    
    api_key_set = bool(os.environ.get("GEMINI_API_KEY"))
    mode = "REAL (Gemini API)" if api_key_set else "MOCK (Schema Verification Only)"
    print(f"=== Running Trace Verification in {mode} Mode ===")
    
    total_recall = 0.0
    count = 0
    
    for filename in files:
        filepath = os.path.join(trace_dir, filename)
        if not os.path.exists(filepath):
            continue
            
        user_prompts, expected_recs = parse_trace_file(filepath)
        print(f"\nTrace: {filename}")
        print(f"  Expected shortlists: {[r['name'] for r in expected_recs]}")
        print(f"  User prompts count: {len(user_prompts)}")
        
        if api_key_set:
            recall, ended = run_real_replay(user_prompts, expected_recs)
        else:
            recall, ended = run_mock_replay(user_prompts, expected_recs)
            
        print(f"  Recall@10: {recall:.1%}, Conversation Ended: {ended}")
        total_recall += recall
        count += 1
        
    if count > 0:
        mean_recall = total_recall / count
        print(f"\n==========================================")
        print(f"Mean Recall@10 across {count} traces: {mean_recall:.1%}")
        print(f"==========================================")

if __name__ == "__main__":
    main()
