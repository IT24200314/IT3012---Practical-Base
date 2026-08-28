# logic_engine.py

class KnowledgeBase:
    """
    A Declarative Propositional Logic Knowledge Base with a
    Forward Chaining Inference Engine using Horn Clauses and Modus Ponens.
    """

    def __init__(self):
        self.facts = set()  # Store unique string facts
        self.rules = []     # Store rules as tuples: (premise_list, conclusion_string)

    def tell_fact(self, fact_string: str):
        """Adds a known atomic fact to the Knowledge Base."""
        self.facts.add(fact_string)

    def tell_rule(self, premise_list: list, conclusion_string: str):
        """Adds a Horn Clause rule (premises => conclusion) to the Knowledge Base."""
        self.rules.append((premise_list, conclusion_string))

    def clear_facts(self):
        """Clears all dynamic perceptual facts from the Knowledge Base."""
        self.facts.clear()

    def forward_chain(self):
        """
        Data-Driven Forward Chaining algorithm.
        Repeatedly applies Modus Ponens on Horn Clauses until no new facts can be deduced.
        """
        new_facts_added = True
        while new_facts_added:
            new_facts_added = False
            for premises, conclusion in self.rules:
                if conclusion not in self.facts:
                    # Modus Ponens Check: IF ALL premises ARE IN facts
                    if all(premise in self.facts for premise in premises):
                        self.facts.add(conclusion)
                        new_facts_added = True
