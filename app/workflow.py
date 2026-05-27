from langgraph.graph import END, StateGraph

from app.agents.background_turbo import BackgroundGeneratorAgent
from app.agents.decorator import DecoratorAgent
from app.agents.harmonize import HarmonizerAgent
from app.agents.preprocessor import PreprocessorAgent
from app.state import GraphState


def create_workflow():
    preprocessor = PreprocessorAgent()
    background = BackgroundGeneratorAgent()
    harmonizer = HarmonizerAgent()
    decorator = DecoratorAgent()
    
    # create graph
    workflow = StateGraph(GraphState)
    
    # add nodes
    workflow.add_node("preprocess", preprocessor.preprocess)
    workflow.add_node("background", background.generate_background)
    workflow.add_node("harmonize", harmonizer.harmonize)
    workflow.add_node("decorate", decorator.decorate)
    workflow.add_node("make_shot", decorator.make_shot)
    
    # add edges
    workflow.set_entry_point("preprocess")
    workflow.add_edge("preprocess", "background")
    workflow.add_edge("background", "harmonize")
    workflow.add_edge("harmonize", "decorate")
    workflow.add_conditional_edges(
        "decorate",
        decorator.loop_check,
        {
            "continue": "background",
            "next_shot": "make_shot",
            "end": END,
        },
    )
    workflow.add_conditional_edges(
        "make_shot",
        decorator.loop_check,
        {
            "continue": "background",
            "next_shot": "make_shot",
            "end": END,
        },
    )
    #workflow.add_edge("decorate", END)
    
    return workflow.compile()