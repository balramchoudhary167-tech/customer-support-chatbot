import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class CustomerSupportChatbot:

    def __init__(self):

        # 1. Settings
        self.similarity_threshold = 0.55
        self.direct_match_threshold = 0.80
        self.top_k = 10

        # 2. Dataset path
        project_dir = Path(__file__).resolve().parent.parent
        dataset_path = project_dir / "cleaned_customer_support.csv"

        # 3. Load dataset
        self.df = pd.read_csv(dataset_path)

        required_columns = [
            "instruction",
            "response",
            "category",
            "intent"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in self.df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing dataset columns: {missing_columns}"
            )

        self.df = self.df.dropna(
            subset=["instruction", "response", "intent"]
        ).reset_index(drop=True)

        if self.df.empty:
            raise ValueError("Dataset has no usable data.")

        self.df["instruction"] = (
            self.df["instruction"].astype(str)
        )

        self.df["response"] = (
            self.df["response"].astype(str)
        )

        self.df["intent"] = (
            self.df["intent"].astype(str).str.strip()
        )

        self.questions = self.df["instruction"].tolist()
        self.intents = self.df["intent"].tolist()

        # 4. Load Sentence Transformer
        self.model_name = "all-MiniLM-L6-v2"
        self.model = SentenceTransformer(self.model_name)

        # Build a cache key from the dataset and model
        dataset_hash = hashlib.sha256(
            dataset_path.read_bytes()
        ).hexdigest()
        cache_key = hashlib.sha256(
            f"{self.model_name}:{dataset_hash}:v1".encode()
        ).hexdigest()[:20]

        self.cache_dir = project_dir / "cache"
        self.cache_key = cache_key

        # 5. Load or create question embeddings
        self.question_embeddings = self.get_cached_embeddings(
            self.questions,
            "questions"
        )

        # 6. Prepare refund policy data
        policy_rows = self.df[
            self.df["intent"].str.lower()
            == "check_refund_policy"
        ].reset_index(drop=True)

        self.policy_responses = (
            policy_rows["response"].tolist()
        )

        self.policy_embeddings = None

        if not policy_rows.empty:

            self.policy_embeddings = self.get_cached_embeddings(
                self.policy_responses,
                "refund_policy"
            )

    # ----------------------------------
    # Embedding Cache
    # ----------------------------------

    def get_cached_embeddings(self, texts, name):

        cache_path = self.cache_dir / f"{name}_{self.cache_key}.npy"

        try:
            if cache_path.exists():
                embeddings = np.load(cache_path, allow_pickle=False)

                if (
                    embeddings.ndim == 2
                    and embeddings.shape[0] == len(texts)
                    and embeddings.shape[1] == self.model.get_sentence_embedding_dimension()
                    and np.issubdtype(embeddings.dtype, np.floating)
                    and np.isfinite(embeddings).all()
                ):
                    print(f"Loaded cached {name} embeddings.")
                    return embeddings

        except (OSError, ValueError, EOFError):
            pass

        print(f"Creating {name} embeddings...")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            temp_path = cache_path.with_suffix(".tmp.npy")
            np.save(temp_path, embeddings, allow_pickle=False)
            temp_path.replace(cache_path)
            print(f"Saved {name} embeddings.")

        except OSError as error:
            print(f"Could not save embedding cache: {error}")

        return embeddings

    # ----------------------------------
    # Damage Keyword Detection
    # ----------------------------------

    def contains_damage_keyword(self, text):

        words = re.findall(r"[a-z]+", text.lower())

        damage_words = {
            "damage", "damaged", "defect", "defective",
            "broken", "cracked", "scratched"
        }

        return bool(damage_words.intersection(words))

    # ----------------------------------
    # Intent Voting
    # ----------------------------------

    def get_intent_vote(self, scores):

        top_indices = scores.argsort()[
            -self.top_k:
        ][::-1]

        votes = {}

        for index in top_indices:

            intent = self.intents[index]
            score = max(float(scores[index]), 0.0)

            votes[intent] = (
                votes.get(intent, 0.0) + score ** 2
            )

        if not votes:
            return self.intents[int(scores.argmax())], top_indices

        return max(votes, key=votes.get), top_indices

    # ----------------------------------
    # Special Intent Routing
    # ----------------------------------

    def get_special_intent(self, question):

        text = question.lower().strip()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text)

        tracking_phrases = [
            "track my order",
            "track my package",
            "track my parcel",
            "tracking my order",
            "where is my order",
            "where is my package",
            "where is my parcel",
            "where s my order",
            "order tracking",
            "track order",
            "tracking number",
            "track my shipment",
            "where is my shipment"
        ]

        delivery_time_phrases = [
            "when will",
            "when can",
            "when should",
            "when is",
            "when does",
            "when my package arrive",
            "when my order arrive",
            "when my parcel arrive",
            "how long",
            "delivery date",
            "expected delivery",
            "eta",
            "arrival time",
            "arrive"
        ]

        refund_status_phrases = [
            "refund status",
            "status of my refund",
            "track my refund",
            "track refund",
            "refund update",
            "refund updates"
        ]

        if any(
            phrase in text for phrase in refund_status_phrases
        ):
            return "track_refund"

        if any(
            phrase in text for phrase in delivery_time_phrases
        ):
            return "delivery_period"

        if any(
            phrase in text for phrase in tracking_phrases
        ):
            return "track_order"

        return None

    # ----------------------------------
    # Main Chatbot Response Function
    # ----------------------------------

    def get_response(self, user_question):

        user_question = user_question.strip()

        if not user_question:
            return {
                "success": False,
                "answer": "Please enter a question."
            }

        # 1. Create question embedding
        query_embedding = self.model.encode(
            [user_question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # 2. Calculate cosine similarity
        scores = cosine_similarity(
            query_embedding,
            self.question_embeddings
        )[0]

        best_index = int(scores.argmax())
        best_score = float(scores[best_index])

        # 3. Top matching questions
        top_indices = scores.argsort()[-3:][::-1]

        top_matches = [
            {
                "question": self.questions[int(i)],
                "similarity": round(float(scores[i]), 3)
            }
            for i in top_indices
        ]

        # 4. Special intent routing
        special_intent = self.get_special_intent(
            user_question
        )

        if special_intent is not None:

            matching_indices = [
                i for i, intent in enumerate(self.intents)
                if intent.lower() == special_intent
            ]

            if matching_indices:
                selected_index = max(
                    matching_indices,
                    key=lambda i: scores[i]
                )
            else:
                selected_index = best_index

        else:

            # Reject unrelated questions
            if (
                best_score < self.similarity_threshold
                and not (
                    self.contains_damage_keyword(user_question)
                    and self.policy_embeddings is not None
                    and len(self.policy_responses) > 0
                )
            ):
                return {
                    "success": False,
                    "answer": (
                        "Sorry, I could not find a relevant answer. "
                        "Please rephrase your question or contact "
                        "customer support."
                    ),
                    "similarity": round(best_score, 3),
                    "top_matches": top_matches
                }

            # Strong match
            if best_score >= self.direct_match_threshold:
                selected_index = best_index

            else:
                # Weighted intent voting
                predicted_intent, candidate_indices = (
                    self.get_intent_vote(scores)
                )

                same_intent_indices = [
                    int(i)
                    for i in candidate_indices
                    if self.intents[i] == predicted_intent
                ]

                if same_intent_indices:
                    selected_index = max(
                        same_intent_indices,
                        key=lambda i: scores[i]
                    )
                else:
                    selected_index = best_index

        # 5. Damaged product handling
        if (
            self.contains_damage_keyword(user_question)
            and self.policy_embeddings is not None
            and len(self.policy_responses) > 0
        ):

            policy_scores = cosine_similarity(
                query_embedding,
                self.policy_embeddings
            )[0]

            policy_index = int(policy_scores.argmax())

            return {
                "success": True,
                "intent": "check_refund_policy",
                "answer": self.policy_responses[policy_index],
                "note": (
                    "This is general dataset information. "
                    "Actual refund eligibility is not confirmed."
                ),
                "similarity": round(
                    float(policy_scores[policy_index]), 3
                ),
                "top_matches": top_matches
            }

        # 6. Return final answer
        return {
            "success": True,
            "intent": self.intents[selected_index],
            "matched_question": self.questions[selected_index],
            "similarity": round(
                float(scores[selected_index]), 3
            ),
            "answer": self.df.iloc[selected_index]["response"],
            "top_matches": top_matches
        }