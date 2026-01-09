"""
Basic Matching Example
基础匹配示例

This example demonstrates how to use the MatchingEngine for
supply-demand matching in vocational education.
"""

import sys
sys.path.append('..')

from inference import MatchingEngine, GapAnalysisReport


def example_single_match():
    """Single demand-supply matching example"""
    print("=" * 60)
    print("Example 1: Single Matching")
    print("=" * 60)

    # Initialize engine (without pretrained weights for demo)
    engine = MatchingEngine(model_path=None, use_rag=False)

    # African job requirement (Demand)
    demand = """
    Software Developer position in Lagos, Nigeria.
    Requirements: Python programming, web development with Django/Flask,
    database management with PostgreSQL, REST API development,
    experience with cloud platforms (AWS/Azure).
    """

    # Chinese vocational course (Supply)
    supply = """
    Full Stack Web Development Training Program.
    This course covers Python programming fundamentals, web frameworks
    including Django and Flask, SQL and PostgreSQL database design,
    RESTful API development, and introduction to cloud computing.
    """

    # Perform matching
    result = engine.match(
        demand_text=demand,
        supply_text=supply,
        skill_category_id=1,  # IT category
        return_details=True
    )

    print(f"\nDemand: Software Developer (Lagos, Nigeria)")
    print(f"Supply: Full Stack Web Development Course")
    print(f"\nResults:")
    print(f"  Match Score: {result['match_score']:.4f}")
    print(f"  Cosine Similarity: {result['cosine_similarity']:.4f}")

    if 'skill_gaps' in result:
        print(f"\n  Skill Gap Analysis:")
        for skill, prob in result['skill_gaps'].items():
            print(f"    - {skill}: {prob:.4f}")


def example_gap_analysis():
    """Detailed skill gap analysis example"""
    print("\n" + "=" * 60)
    print("Example 2: Skill Gap Analysis")
    print("=" * 60)

    engine = MatchingEngine(model_path=None, use_rag=False)

    # Perform gap analysis
    report = engine.analyze_gap(
        demand_text="Software Developer requiring cloud and DevOps skills",
        demand_skills=["Python", "Django", "AWS", "Docker", "Kubernetes"],
        supply_text="Web Development course covering backend development",
        supply_skills=["Python", "Django", "Flask", "PostgreSQL"]
    )

    print(f"\nGap Analysis Report:")
    print(f"  Overall Match Score: {report.overall_match_score:.4f}")
    print(f"  Skill Coverage: {report.skill_coverage:.2%}")
    print(f"  Missing Skills: {', '.join(report.missing_skills)}")

    print(f"\n  Recommendations:")
    for rec in report.recommendations:
        print(f"    - {rec}")


def example_batch_matching():
    """Find best matches from candidate pool"""
    print("\n" + "=" * 60)
    print("Example 3: Finding Best Matches")
    print("=" * 60)

    engine = MatchingEngine(model_path=None, use_rag=False)

    # Job requirement
    demand = """
    Data Analyst position in Nairobi, Kenya.
    Requirements: Python, SQL, data visualization,
    statistical analysis, machine learning basics.
    """

    # Course candidates
    candidates = [
        {
            "text": "Data Science and Analytics Program - Python, SQL, Tableau, Statistics",
            "skill_category_id": 1,
            "metadata": {"course_id": "DS001", "duration": "6 months"}
        },
        {
            "text": "Web Development Bootcamp - HTML, CSS, JavaScript, React",
            "skill_category_id": 1,
            "metadata": {"course_id": "WD001", "duration": "3 months"}
        },
        {
            "text": "Machine Learning Engineering - Python, TensorFlow, Deep Learning",
            "skill_category_id": 1,
            "metadata": {"course_id": "ML001", "duration": "9 months"}
        },
        {
            "text": "Business Intelligence Training - SQL, Power BI, Excel Analytics",
            "skill_category_id": 4,
            "metadata": {"course_id": "BI001", "duration": "4 months"}
        },
    ]

    # Find best matches
    matches = engine.find_best_matches(demand, candidates, top_k=4)

    print(f"\nJob: Data Analyst (Nairobi, Kenya)")
    print(f"\nTop Matching Courses:")
    for i, match in enumerate(matches, 1):
        candidate = match['candidate']
        print(f"\n  {i}. Score: {match['score']:.4f}")
        print(f"     Course: {candidate['text'][:50]}...")
        if 'metadata' in candidate:
            print(f"     Duration: {candidate['metadata'].get('duration', 'N/A')}")


def example_multilingual():
    """Multilingual matching example"""
    print("\n" + "=" * 60)
    print("Example 4: Multilingual Matching")
    print("=" * 60)

    engine = MatchingEngine(model_path=None, use_rag=False)

    # French job posting (Senegal)
    demand_fr = """
    Développeur Web à Dakar, Sénégal.
    Compétences requises: programmation Python, développement web,
    gestion de bases de données, APIs RESTful.
    """

    # Chinese course description
    supply_zh = """
    全栈网页开发培训课程。
    本课程涵盖Python编程基础、Django和Flask网页框架、
    SQL数据库设计、RESTful API开发。
    """

    result = engine.match(demand_fr, supply_zh, skill_category_id=1)

    print(f"\nDemand (French): Développeur Web - Dakar, Sénégal")
    print(f"Supply (Chinese): 全栈网页开发培训课程")
    print(f"\nCross-lingual Matching:")
    print(f"  Match Score: {result['match_score']:.4f}")
    print(f"  Cosine Similarity: {result['cosine_similarity']:.4f}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("China-Africa Vocational Education Matching System")
    print("中非职教供需精准匹配系统演示")
    print("=" * 60)

    example_single_match()
    example_gap_analysis()
    example_batch_matching()
    example_multilingual()

    print("\n" + "=" * 60)
    print("Demo completed!")
    print("=" * 60)
