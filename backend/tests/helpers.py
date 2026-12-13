"""Helpers shared by the API tests."""

import json
from dataclasses import dataclass
from uuid import UUID

import httpx
import pandas as pd

from app.services.dataset_processing import DatasetProcessingService


async def upload_and_process(
    client: httpx.AsyncClient, headers: dict[str, str], *, name: str, csv_text: str
) -> UUID:
    files = {"file": ("talk.csv", csv_text.encode("utf-8"), "text/csv")}
    data = {"name": name}
    res = await client.post("/api/v1/datasets/upload", headers=headers, files=files, data=data)
    assert res.status_code == 201, res.text
    payload = res.json()["data"]
    dataset_id = UUID(payload["dataset_id"])
    job_id = UUID(payload["job_id"])
    await DatasetProcessingService().process_dataset(dataset_id, job_id)
    return dataset_id


async def upload_frame(client, headers, frame: pd.DataFrame, name: str) -> str:
    up = await client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
        data={"name": name},
    )
    assert up.status_code == 201, up.text
    data = up.json()["data"]
    await DatasetProcessingService().process_dataset(UUID(data["dataset_id"]), UUID(data["job_id"]))
    return data["dataset_id"]


def conversation(client, headers, dataset):
    conversation_id = None

    async def ask(message):
        nonlocal conversation_id
        r = await client.post(
            "/api/v1/chat",
            headers=headers,
            json={
                "dataset_id": str(dataset),
                "conversation_id": conversation_id,
                "message": message,
            },
        )
        assert r.status_code == 200, r.text
        answer = r.json()["data"]
        conversation_id = answer["conversation_id"]
        return answer

    return ask


def table(answer):
    assert answer["agent_actions"], answer["content"]
    artifact = next(
        a for a in answer["agent_actions"][0]["artifacts"] if a["artifact_type"] == "table"
    )
    return artifact["preview"]["preview_rows"]


@dataclass
class _Reply:
    content: str


class ScriptedLLM:
    is_available = True

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[list] = []

    async def complete(self, messages, **kwargs):
        self.calls.append(messages)
        if not self.replies:
            raise AssertionError("planner asked the model more times than scripted")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _Reply(reply if isinstance(reply, str) else json.dumps(reply))
