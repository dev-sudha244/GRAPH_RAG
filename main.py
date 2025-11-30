
import os
import json
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_community.graphs import Neo4jGraph
from langchain_classic.chains import LLMChain
from langchain_core.prompts import PromptTemplate


# ------------- Helper: Convert JSON to text -------------
def json_to_text(data: dict, source_name: str = "") -> str:
    """
    Simple converter: flattens JSON into readable text.
    """
    header = f"Source: {source_name}\n" if source_name else ""
    body = json.dumps(data, indent=2)
    return header + body


# ------------- Custom Cypher QA Chain (Replaces deprecated GraphCypherQAChain) -------------
def create_cypher_qa_chain(llm, graph, cypher_prompt):
    """
    Create a custom Cypher QA chain for Neo4j.
    Step 1: LLM generates Cypher query from natural language
    Step 2: Execute Cypher against Neo4j
    Step 3: Format results into natural language answer
    """
    
    def invoke_qa(question: str):
        try:
            # Step 1: Generate Cypher query
            llm_chain = LLMChain(llm=llm, prompt=cypher_prompt)
            cypher_query = llm_chain.run(
                schema=graph.get_schema(), 
                question=question
            )
            
            # Step 2: Execute Cypher query against Neo4j
            db_result = graph.query(cypher_query.strip())
            
            # Step 3: Generate natural language answer from results
            answer_prompt = PromptTemplate(
                input_variables=["question", "result"],
                template="""Based on the database query result, answer this question concisely:

Question: {question}

Database Result: {result}

Answer:""",
            )
            answer_chain = LLMChain(llm=llm, prompt=answer_prompt)
            answer = answer_chain.run(question=question, result=str(db_result))
            
            return {
                "result": answer.strip(),
                "cypher": cypher_query.strip(),
                "db_result": db_result
            }
        except Exception as e:
            return {
                "result": f"Error: {str(e)}",
                "cypher": "",
                "db_result": []
            }
    
    return invoke_qa


# ------------- Main Streamlit App -------------
def main():
    st.set_page_config(
        layout="wide",
        page_title="Rakshak Graph-RAG",
        page_icon="🛡️",
    )

    st.sidebar.title("Rakshak – Graph-RAG Console")

    load_dotenv()

    # ---------- 1. GEMINI API KEY ----------
    st.sidebar.subheader("Gemini API Key")
    if "GEMINI_API_KEY" not in st.session_state:
        gemini_key = st.sidebar.text_input("Enter your Google Gemini API Key:", type="password")
        if gemini_key:
            os.environ["GOOGLE_API_KEY"] = gemini_key
            st.session_state["GEMINI_API_KEY"] = gemini_key
            st.sidebar.success("Gemini API key set ✅")
    else:
        gemini_key = st.session_state["GEMINI_API_KEY"]

    llm = None
    if gemini_key:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=gemini_key,
        )

    # ---------- 2. Neo4j connection ----------
    st.sidebar.subheader("Neo4j Connection")
    if "neo4j_connected" not in st.session_state:
        neo4j_url = st.sidebar.text_input("Neo4j URL:", value="neo4j+ssc://<your-neo4j-id>.databases.neo4j.io")
        neo4j_user = st.sidebar.text_input("Neo4j Username:", value="neo4j")
        neo4j_pass = st.sidebar.text_input("Neo4j Password:", type="password")

        connect_btn = st.sidebar.button("Connect to Neo4j")
        if connect_btn and neo4j_url and neo4j_pass:
            try:
                graph = Neo4jGraph(
                    url=neo4j_url,
                    username=neo4j_user,
                    password=neo4j_pass,
                )
                # Test query
                graph.query("RETURN 1 AS ok")
                st.session_state["graph"] = graph
                st.session_state["neo4j_connected"] = True
                st.sidebar.success("Connected to Neo4j ✅")
            except Exception as e:
                st.sidebar.error(f"Neo4j connection failed: {e}")
    else:
        graph: Neo4jGraph = st.session_state["graph"]

    st.title("🛡️ Rakshak – Graph RAG over Patrol & Agent Intelligence")

    if not llm:
        st.warning("Please set your Gemini API key in the sidebar to continue.")
        return

    if "neo4j_connected" not in st.session_state:
        st.warning("Please connect to Neo4j in the sidebar before uploading data.")
        return

    graph: Neo4jGraph = st.session_state["graph"]

    # ---------- 3. Upload JSON from agents ----------
    st.subheader("Step 1: Upload Agent JSON Outputs")
    uploaded_files = st.file_uploader(
        "Upload one or more JSON files (audio/image/video/text/aggregated).",
        type=["json"],
        accept_multiple_files=True,
    )

    if uploaded_files and "qa_chain" not in st.session_state:
        with st.spinner("Building Rakshak Knowledge Graph from JSON..."):
            docs: list[Document] = []

            for uf in uploaded_files:
                try:
                    data = json.load(uf)
                    text = json_to_text(data, source_name=uf.name)
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={"source": uf.name},
                        )
                    )
                except Exception as e:
                    st.error(f"Failed to read {uf.name} as JSON: {e}")

            if not docs:
                st.error("No valid JSON documents found. Please upload proper JSON files.")
                return

            # Clear graph before each run (dev mode)
            st.info("Clearing existing Neo4j graph (dev mode)...")
            graph.query("MATCH (n) DETACH DELETE n")

            # ---------- 4. LLM Graph Transformer with Rakshak schema ----------
            allowed_nodes = [
                "Event",
                "Location",
                "Person",
                "PatrolTeam",
                "Weapon",
                "SuspiciousActivity",
                "Evidence",
                "Risk",
                "Vehicle",
                "TimeWindow",
            ]

            allowed_relationships = [
                "OCCURRED_AT",
                "REPORTED_BY",
                "INVOLVES_PERSON",
                "INVOLVES_WEAPON",
                "HAS_EVIDENCE",
                "HAS_RISK",
                "USES_VEHICLE",
                "NEXT_EVENT",
                "OBSERVED_NEAR",
                "LINKED_TO",
            ]

            transformer = LLMGraphTransformer(
                llm=llm,
                allowed_nodes=allowed_nodes,
                allowed_relationships=allowed_relationships,
                node_properties=True,
                relationship_properties=False,
            )

            graph_docs = transformer.convert_to_graph_documents(docs)

            # Insert into Neo4j
            graph.add_graph_documents(graph_docs, include_source=True)

            st.success(f"Ingested {len(docs)} JSON file(s) into Rakshak Neo4j graph ✅")

            # ---------- 5. Prepare Graph-RAG (Custom Cypher QA Chain) ----------
            cypher_prompt_tmpl = """
Task: Generate a Cypher query to answer a question over the Rakshak security knowledge graph.

Use ONLY the relationship types and properties that appear in the schema.

SCHEMA:
{schema}

Guidelines:
- Do NOT explain the query.
- Do NOT answer in natural language.
- Output ONLY a valid Cypher query.
- If the question cannot be answered from the graph, generate a query that safely returns no rows.
- Always use proper Cypher syntax (MATCH, WHERE, RETURN).

Question: {question}

Cypher Query:"""

            question_prompt = PromptTemplate(
                template=cypher_prompt_tmpl,
                input_variables=["schema", "question"],
            )

            qa_chain = create_cypher_qa_chain(llm, graph, question_prompt)

            st.session_state["qa_chain"] = qa_chain
            st.session_state["graph_schema"] = graph.get_schema()

    # ---------- 6. Ask questions (Graph-RAG) ----------
    if "qa_chain" in st.session_state:
        st.subheader("Step 2: Ask Rakshak Intelligence Questions (Graph-RAG)")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            question = st.text_input(
                "Ask a question:",
                placeholder="E.g., 'Which locations have suspicious activity?' or 'What weapons were detected near Baisaran?'"
            )
        
        with col2:
            submit = st.button("🔍 Ask", key="ask_btn")

        if submit and question:
            with st.spinner("Querying Rakshak graph with Graph-RAG..."):
                qa_chain = st.session_state["qa_chain"]
                res = qa_chain(question)
                
                # Display answer
                st.markdown("### 📋 Answer")
                st.write(res["result"])
                
                # Display generated Cypher query (for debugging)
                with st.expander("View Generated Cypher Query"):
                    st.code(res["cypher"], language="cypher")
                
                # Display raw database result
                with st.expander("View Raw Database Result"):
                    st.json(res["db_result"])

        # Optional: Show schema for debugging
        with st.expander("Show current Neo4j schema (for debugging)"):
            st.text(st.session_state.get("graph_schema", ""))


if __name__ == "__main__":
    main()