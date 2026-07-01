"""Specialist sub-agents delegated to by the stage-3 supervisor.

- ``search_agent.run_search_agent`` — web research (WebSearchTool only).
- ``code_agent.run_code_agent``     — file/shell implementation + todo progress.

Both take the shared :class:`~Laoyuclaw.graph.state.LaoyuGraphState` (for the
runtime, model config, and any prior research notes), run their own ReAct loop
on a *local* message list via ``core.agent.react_steps``, stream events through
the supervisor's ``writer``, and return a plain result dict.
"""
