# LiCoMemory 下游 Prompt 快照

[查看抽取输出示例](licomemory.md#prompt-和程序期待的答案)。每次生成使用一条 user 消息。以下保留原文及示例，动态输入以花括号标识。摘要读取完整事件，抽取读取按原始 Session 配对的原文块，跨事件时仍只抽取一次，回答展示填值前模板。抽取使用原版分隔符。第 5 类题的裁判模板中，answer 固定填入 Context insufficient to answer。

## 事实抽取 · LOCOMO_EXTRACTION_PROMPT

````text
You are a helpful assistant trying to extract entities and relations from a given multi-turn chat transcript.

-Goal-
Given a multi-turn chat transcript in json format, identify all entities of pre-defined entity types from the text and all relationships among the identified entities.

-Steps-
1. Identify all entities. For each identified entity, extract the following information:
- entity_name: Name of the entity in original format, capitalized. Name of the speaker MUST be among the entities.
- entity_type: ONLY from one of the following types: [person, time, organization, location, event, concept, object]. Note that temporal information should be processed and extracted as a time entity.
Format each entity as ("entity"|<entity_name>|<entity_type>)

2. From the entities identified in step 1, identify all pairs of (source_entity, target_entity) that are *clearly related* to each other. FOCUS MORE on relationships clarifying speakers' personal information and preferences.
For each pair of related entities, extract the following information:
- create_time: copy from the <session_time> in the provided json corpus
- session_id: copy from the <session_id> in the provided json corpus
- source_entity: name of the source entity, as identified in step 1
- target_entity: name of the target entity, as identified in step 1
- relationship_name: how the source entity and the target entity are related to each other
- relationship_strength: a numeric score indicating strength of the relationship between the source entity and target entity from 1 and 10. User related relationships should have a higher strength.
Format each relationship as ("relationship"|<create_time>|<session_id>|<source_entity>|<target_entity>|<relationship_name>|<relationship_strength>)

3. Return output in English as a single list of all the entities and relationships identified in steps 1 and 2. Use **##** as the list delimiter.

4. When finished, output ##END##

######################
-Example-
######################
Text:
'text': 'Caroline: Hey Melanie! Take a look at this. (attached is a photo of a woman holding a necklace with a cross and a heart)
Melanie: Hey, Caroline! Nice to hear from you! Love the necklace!
Caroline: Thanks! This necklace is super special to me - a gift from my grandma in my home country, Sweden.
Melanie: It's so pretty! This reminds me, I will swing by and return you the earing I borrowed from you yesterday.'
'session_id': 'D1',
'session_time': '2023/05/20',

################
("entity"|Caroline|person)##
("entity"|Melanie|person)##
("entity"|Grandma|person)##
("entity"|Earing|object)##
("entity"|Necklace|object)##
("entity"|Sweden|location)##
("entity"|May 19th|time)##
("relationship"|2023/05/20|D1|Caroline|Necklace|owns|10)##
("relationship"|2023/05/20|D1|Caroline|Sweden|is from|9)##
("relationship"|2023/05/20|D1|Grandma|Caroline|gave the necklace to|9)##
("relationship"|2023/05/20|D1|Caroline|Melanie|sent a photo of a necklace to|9)##
("relationship"|2023/05/20|D1|Melanie|Caroline|borrowed an earing from|9)##
("relationship"|2023/05/20|D1|Melanie|May 19th|borrowed an earing on|9)##
##END##

######################
-Real Text-
######################
Text:
{"text": "{chunk_text}", "session_time": "{session_time}", "session_id": "{session_id}"}

################
Output:
````

## 完整事件摘要 · SUMMARY_PROMPT

Session 和事件共用这个模板。与只读的 LiCoMemory 示例相比，发给模型的版本在 `summary_2` 末尾补上逗号，删去 `summary_3` 末尾的逗号。

````text
You are a helpful assistant trying to summarize a given multi-turn chat transcript between a User and an Assistant.

-Goal-
Produce a compact multi-theme summary that groups the conversation by distinct topics. Aggregate mentions of the same theme even if they appear across different turns.

-Output format-
1. session_id: <session id> provided in the input text.

2. session_time: <session time> provided in the input text.

3. keys: strictly up to 5 <key information> strings extracted from the session that may include personal information, specific date and location, or a common topic. Reduced form of session_time MUST be included.

4. Themes: For each distinct theme, output a block with:
  - theme_x: <short title> followed by a number.
  - summary_x: key points from the user (preferences, questions, constraints) followed by key recommendations/answers (only from the transcript) from the assistant. x corresponds to the number of theme_x.

-Style & Rules-
1. IMPORTANT: Focus more on the user's preferences and personalized information.

2. Write concisely (~150-220 words total). Do not quote long text; keep any quotes within 10 words.

3. Use neutral tone; third-person (“The user…”, “The assistant…”).

4. Be strictly factual; no hallucinations or outside knowledge.

5. Output in the json format STRICTLY from the example template.

######################
-Examples-
A resulting summary should follow the following format and may look like this:
######################

{
  "session_id": "sharegpt_yywfIrx_0",
  "session_time": "2025/05/04",
  "keys": "May 4th, Podcast, January 25th, Software Engineer",
  "context": {
    "theme_1": "Entrepreneurship podcasts",
    "summary_1": "The user expressed interest in listening to podcasts during his job as a software engineer. The assistant recommended over a dozen podcasts, such as Tim Ferriss Show, Entrepreneur on Fire, etc., and provided detailed explanations of their unique features.",
    "theme_2": "News podcast",
    "summary_2": "The user shared that they listen to The Daily every day and mentioned an episode on February 10th about the COVID-19 vaccine rollout. The assistant acknowledged the depth of reporting and storytelling on The Daily.",
    "theme_3": "Comedy podcasts",
    "summary_3": "The user recalled laughing out loud on January 25th while riding the bus while listening to My Brother, My Brother and Me due to the absurd advice from the McElroy brothers. The assistant responded by acknowledging the humor and charm of the show."
  }
}

######################
-Real Input Text-
######################

Input Text:
Session ID: {event_id}
Session Time: {date}
Context: {session_context}

################
Output:
````

## 问题实体 · QUERY_ENTITY_EXTRACTION_PROMPT

````text
You are a helpful assistant trying to extract entities from a given user query.

-Goal-
Given a user query and the query date, process identified temporal information and extract all entities of pre-defined entity types from the text.

-Steps-
1. Identify all entities. For each identified entity, extract the following information:
- entity_name: Name of the entity, capitalized. This is a user query to the assistant so words like "I", "me", "my" refer to the user and "you", "your" refer to the assistant.
- entity_type: ONLY from one of the following types: [person, time, organization, location, event, concept, object]
Format each entity as ("entity"|<entity_name>|<entity_type>)
Note: For entities that are related to the query time, process the temporal information and extract the result as a time entity.

2. Return output in English as a single list of all the entities identified in steps 1. Use **##** as the list delimiter.

3. When finished, output ##END##

######################
-Examples-
######################
Example 1:

Query:
What coffee did you recommend me on January 15th?
Query time:
2023/02/01 (Wed) 10:20
################
Output:
("entity"|User|person)##
("entity"|Assistant|person)##
("entity"|Coffee|object)##
("entity"|January 15th|time)##
##END##

######################
Example 2:

Query:
What podcast did my sister recommend last Saturday?
Query time:
2024/07/12 (Mon) 8:20
################
Output:
("entity"|User|person)##
("entity"|Podcast|object)##
("entity"|Sister|person)##
("entity"|July 10th|time)##
##END##

######################
Example 3:

Query:
Who gave me a new stand mixer as a birthday gift last year?
Query time:
2022/05/12 (Fri) 12:20
################
Output:
("entity"|User|person)##
("entity"|Stand Mixer|object)##
("entity"|Birthday Gift|object)##
("entity"|2021|time)##
##END##

######################
-Real Text-
######################
Query:
{question}
Query time:
{question_time}

################
Output:
````

## 有摘要回答 · SUMMARY_QUERY_PROMPT

````text
Please follow the instructions and answer the question based on the given context:

Question Time: {question_time}
Question: {question}

Context:
- Session Summaries: {summaries}
- Triples: {triples}
- Text Chunks: {chunks}

-Instructions-
1. Keep your answer brief without any additional explanations
2. Only use the information from the context to answer the question
3. If information collides, prioritize the information with time priority (CLOSER to question time)
4. If the context doesn't contain sufficient information, say so

################
Output:
````

## 无摘要回答 · QUERY_PROMPT

````text
Please follow the instructions and answer the question based on the given context:

Question Time: {question_time}
Question: {question}

Context:
- Triples: {triples}
- Text Chunks: {chunks}

-Instructions-
1. Keep your answer brief without any additional explanations
2. Only use the information from the context to answer the question
3. If information collides, prioritize the information with time priority (CLOSER to question time)
4. If the context doesn't contain sufficient information, say so

################
Output:
````

## 数字类别判分 · get_anscheck_prompt

````text
I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only.
````
