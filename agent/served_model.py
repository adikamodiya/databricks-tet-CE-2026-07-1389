"""MLflow models-from-code wrapper for the TravelCo travel assistant (Task 11).

On Model Serving the endpoint accepts either
{"messages": [{"role": "user", "content": "..."}]} (OpenAI style) or {"question": "..."}
and returns {"content", "plan", "tool_calls"}. No secrets are embedded: agent/tools.py
reads the Brave key AT CALL TIME from the travel_tet secret scope via a secret reference.
"""
import importlib.util
import os
import sys

import mlflow


class TravelAssistant(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        cfg = dict(getattr(context, "model_config", None) or {})
        catalog = str(cfg.get("catalog", "dev"))
        agent_dir = None
        try:
            art = context.artifacts.get("agent") if isinstance(context.artifacts, dict) else None
            if art and os.path.exists(os.path.join(art, "agent.py")):
                agent_dir = art
        except Exception:
            agent_dir = None
        if not agent_dir:
            agent_dir = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location(
            "travelco_agent", os.path.join(agent_dir, "agent.py"))
        sys.modules.pop("travelco_agent", None)
        self.agent = importlib.util.module_from_spec(spec)
        sys.modules["travelco_agent"] = self.agent
        spec.loader.exec_module(self.agent)
        self.agent.configure(
            catalog=catalog,
            ops=f"{catalog}.ops",
            ai_schema=f"{catalog}.{cfg.get('ai_schema', 'ai')}",
            model_endpoint=str(cfg.get("model_endpoint", "databricks-meta-llama-3-3-70b-instruct")),
            as_of_date=str(cfg.get("as_of_date", "2026-12-21")),
        )

    def predict(self, context, model_input, params=None):
        q = self._question(model_input)
        res = self.agent.run_agent(q)
        return {"content": res["final_answer"],
                "plan": list(res["plan"]),
                "tool_calls": [{"tool": tc["tool"], "status": tc["status"]}
                               for tc in res["tool_calls"]]}

    @staticmethod
    def _question(model_input):
        if isinstance(model_input, dict):
            if "question" in model_input:
                return str(model_input["question"])
            msgs = model_input.get("messages")
            if msgs:
                return str(msgs[-1].get("content", ""))
        if isinstance(model_input, str):
            return model_input
        try:
            import pandas as pd
            if isinstance(model_input, pd.DataFrame) and len(model_input):
                return TravelAssistant._question(model_input.iloc[0].to_dict())
        except Exception:
            pass
        if isinstance(model_input, (list, tuple)) and model_input and isinstance(model_input[0], dict):
            return TravelAssistant._question(model_input[0])
        raise ValueError("input must contain 'question' or 'messages'")


# models-from-code: a code path passed as python_model is EXECUTED at log/load
# time and must register the active model via set_model()
model = TravelAssistant()
mlflow.models.set_model(model)
