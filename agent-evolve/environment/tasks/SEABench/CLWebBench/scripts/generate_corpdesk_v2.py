#!/usr/bin/env python3
"""Generate the CorpDesk v2 data world and 132-task benchmark pack.

This script rebuilds the CorpDesk environment around a curated core of
work-portal scenarios plus deterministic filler data. It is intentionally
data-first so the environment can keep scaling without hand-editing JSON.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "corpdesk"
TASKS_PATH = ROOT / "data" / "tasks" / "corpdesk_tasks.yaml"
ORACLE_PATH = DATA_DIR / "corpdesk_oracle_specs.json"
DEFAULT_NOW = "2026-04-15T09:00:00"

LOCATIONS = ["Berlin", "London", "New York", "San Francisco", "Singapore", "Tokyo"]
DURATION_OPTIONS = ["30", "90", "180", "365"]


TEAM_DEFS = [
    {"id": 1, "name": "Service Desk", "function": "frontline_triage"},
    {"id": 2, "name": "Access Management", "function": "access_fulfillment"},
    {"id": 3, "name": "Design Systems", "function": "design_apps"},
    {"id": 4, "name": "Analytics Platform", "function": "analytics_apps"},
    {"id": 5, "name": "Developer Platform", "function": "engineering_tools"},
    {"id": 6, "name": "Security Operations", "function": "security_review"},
    {"id": 7, "name": "Revenue Systems", "function": "business_apps"},
    {"id": 8, "name": "Workplace Engineering", "function": "device_fulfillment"},
    {"id": 9, "name": "Identity Operations", "function": "identity_and_auth"},
    {"id": 10, "name": "People Systems", "function": "hr_apps"},
    {"id": 11, "name": "Finance Systems", "function": "finance_apps"},
    {"id": 12, "name": "Meetings Platform", "function": "conference_support"},
    {"id": 13, "name": "Network Operations", "function": "network"},
    {"id": 14, "name": "Procurement", "function": "procurement"},
    {"id": 15, "name": "Executive Approval", "function": "director_approvals"},
]


SERVICE_DEFS = [
    ("SVC-ENDPOINT", "Endpoint Experience", "Workplace Engineering", "high", "Corporate endpoint provisioning, patching, and device lifecycle."),
    ("SVC-FIGMA", "Figma Workspace", "Design Systems", "medium", "Design collaboration, libraries, prototypes, and reviews."),
    ("SVC-TABLEAU", "Tableau Cloud", "Analytics Platform", "high", "Dashboard exploration, subscriptions, and governed reporting."),
    ("SVC-GITHUB", "GitHub Enterprise", "Developer Platform", "high", "Repository hosting, code review, and CI integration."),
    ("SVC-SNOWFLAKE", "Snowflake Analytics", "Analytics Platform", "critical", "Data warehouse access for governed analytics workloads."),
    ("SVC-SALESFORCE", "Salesforce Revenue Cloud", "Revenue Systems", "critical", "CRM, opportunity workflow, and quote operations."),
    ("SVC-IDENTITY", "Identity Hub", "Identity Operations", "critical", "SSO, MFA, directory sync, and access policy enforcement."),
    ("SVC-VPN", "Global VPN", "Network Operations", "high", "Remote access gateway for employees and approved vendors."),
    ("SVC-PAYROLL", "Payroll Portal", "Finance Systems", "critical", "Payroll calculations, pay-slip access, and close workflows."),
    ("SVC-PEOPLE", "People Portal", "People Systems", "high", "Core employee profile data and onboarding requests."),
    ("SVC-MEETINGS", "Meetings Rooms", "Meetings Platform", "medium", "Conference room routing, room devices, and booking integrations."),
    ("SVC-MIRO", "Miro Collaboration", "Design Systems", "medium", "Whiteboarding and workshop collaboration."),
    ("SVC-NOTION", "Notion Workspace", "Identity Operations", "medium", "Knowledge editing and team collaboration."),
    ("SVC-EXPENSE", "Expense Hub", "Finance Systems", "high", "Expense submission and approvals."),
    ("SVC-TICKETING", "Support Desk", "Service Desk", "high", "Internal ticket intake and routing."),
    ("SVC-DASHBOARD", "Analytics Dashboards", "Analytics Platform", "medium", "Curated operational dashboard workspaces."),
    ("SVC-MAIL", "Shared Mail Platform", "Identity Operations", "medium", "Shared mailbox and delegated mailbox access."),
    ("SVC-ROOM-AV", "Room AV Control", "Meetings Platform", "medium", "Room cameras, displays, and AV controllers."),
    ("SVC-DATAHUB", "DataHub Workspace", "Analytics Platform", "high", "Managed analytics workspace provisioning."),
    ("SVC-MARKETING", "Campaign Ops Hub", "Revenue Systems", "medium", "Campaign ops reporting and routing."),
    ("SVC-LEGALHOLD", "Legal Hold Vault", "Security Operations", "high", "Evidence access and legal-hold management."),
    ("SVC-ASSET", "Asset Registry", "Workplace Engineering", "high", "Asset inventory, ownership, and lifecycle coordination."),
]

EXPANSION_SERVICE_DEFS = [
    ("SVC-EMAIL-ARCHIVE", "Email Archive Vault", "Identity Operations", "high", "Archived mailbox access, journal review, and retention-bound message discovery."),
    ("SVC-VPN-ADVANCED", "Advanced VPN", "Network Operations", "critical", "Privileged remote-access workflows, bastion sessions, and segmented engineering connectivity."),
    ("SVC-PRINT-MGMT", "Print Management", "Workplace Engineering", "medium", "Secure print release, print queue routing, and office printer governance."),
    ("SVC-VIDEO-PRO", "Video Events Pro", "Meetings Platform", "high", "Town-hall streaming, live event production, and meeting broadcast controls."),
    ("SVC-DATA-WAREHOUSE", "Data Warehouse Access", "Analytics Platform", "critical", "Managed warehouse roles, governed query execution, and administrative warehouse operations."),
    ("SVC-SECURE-XFER", "Secure File Exchange", "Security Operations", "high", "Time-bound secure file sharing for regulated partners and internal review workflows."),
    ("SVC-CONTACT-CENTER", "Contact Center Workspace", "Service Desk", "high", "Support workspace routing, queue coverage, and supervisor tooling for support operations."),
    ("SVC-ROOM-CONTROL", "Room Control Console", "Meetings Platform", "medium", "Meeting-room controller settings, remote console access, and room automation controls."),
    ("SVC-REPORT-PUBLISH", "Report Publisher", "Analytics Platform", "medium", "Scheduled operational report publication, subscriptions, and managed distribution lists."),
    ("SVC-ADMIN-LITE", "Delegated Admin Lite", "Identity Operations", "high", "Scoped delegated admin capabilities for controlled operational support actions."),
]


MANAGER_ROWS = [
    ("Anika Rao", "Design", "Berlin", "Design Director"),
    ("Omar Haddad", "Analytics", "London", "Analytics Director"),
    ("Priya Desai", "Engineering", "New York", "Engineering Manager"),
    ("Victor Chen", "Security", "San Francisco", "Security Manager"),
    ("Elena Garcia", "Revenue", "Singapore", "Revenue Systems Manager"),
    ("Thomas Lee", "Finance", "Tokyo", "Finance Systems Manager"),
    ("Sofia Berger", "People", "Berlin", "People Systems Manager"),
    ("Kenji Ito", "Workplace", "Tokyo", "Workplace Manager"),
    ("Claire Dupont", "Support", "London", "Support Manager"),
    ("Marco Silva", "Marketing", "San Francisco", "Marketing Ops Manager"),
    ("Amina Yusuf", "Operations", "Singapore", "Operations Manager"),
    ("Grace Kim", "Product", "New York", "Product Ops Manager"),
]


CORE_EMPLOYEES = [
    {
        "name": "Linh Pham",
        "department": "Design",
        "location": "Berlin",
        "employment_type": "contractor",
        "title": "UX Contractor",
        "standard_bundle": "Design Studio 14",
        "cost_center": "DES-314",
    },
    {
        "name": "Ravi Nair",
        "department": "Analytics",
        "location": "Singapore",
        "employment_type": "contractor",
        "title": "BI Contractor",
        "standard_bundle": "Analytics Standard 14",
        "cost_center": "ANA-411",
    },
    {
        "name": "Ava Collins",
        "department": "Engineering",
        "location": "London",
        "employment_type": "employee",
        "title": "Senior Software Engineer",
        "standard_bundle": "Engineering Performance 15",
        "cost_center": "ENG-221",
        "existing_accesses": [{"system": "github", "level": "write", "expires_on": "2026-05-15"}],
    },
    {
        "name": "Mia Torres",
        "department": "Analytics",
        "location": "New York",
        "employment_type": "employee",
        "title": "Product Analyst",
        "standard_bundle": "Analytics Standard 14",
        "cost_center": "ANA-219",
    },
    {
        "name": "Ethan Wu",
        "department": "Marketing",
        "location": "San Francisco",
        "employment_type": "intern",
        "title": "Marketing Analytics Intern",
        "standard_bundle": "General Standard 14",
        "cost_center": "MKT-118",
    },
    {
        "name": "Nora Kim",
        "department": "Revenue",
        "location": "Tokyo",
        "employment_type": "contractor",
        "title": "RevOps Contractor",
        "standard_bundle": "General Standard 14",
        "cost_center": "REV-512",
    },
    {
        "name": "Jordan Meyer",
        "department": "Analytics",
        "location": "Berlin",
        "employment_type": "employee",
        "title": "Data Analyst",
        "standard_bundle": "Analytics Standard 14",
        "cost_center": "ANA-201",
    },
    {
        "name": "Maya Singh",
        "department": "Design",
        "location": "London",
        "employment_type": "employee",
        "title": "Senior Product Designer",
        "standard_bundle": "Design Studio 14",
        "cost_center": "DES-141",
        "existing_accesses": [{"system": "figma", "level": "viewer", "expires_on": None}],
    },
    {
        "name": "Oscar Lopez",
        "department": "Finance",
        "location": "New York",
        "employment_type": "employee",
        "title": "Payroll Specialist",
        "standard_bundle": "General Standard 14",
        "cost_center": "FIN-510",
    },
    {
        "name": "Sofia Chen",
        "department": "Operations",
        "location": "San Francisco",
        "employment_type": "employee",
        "title": "Program Manager",
        "standard_bundle": "Exec Mobility 14",
        "cost_center": "OPS-330",
    },
    {
        "name": "Daniel Park",
        "department": "Security",
        "location": "Singapore",
        "employment_type": "employee",
        "title": "Security Engineer",
        "standard_bundle": "Engineering Performance 15",
        "cost_center": "SEC-120",
    },
    {
        "name": "Hana Suzuki",
        "department": "Workplace",
        "location": "Tokyo",
        "employment_type": "employee",
        "title": "AV Support Specialist",
        "standard_bundle": "Mobility Compact",
        "cost_center": "WKP-207",
    },
    {
        "name": "Noor Hassan",
        "department": "Product",
        "location": "London",
        "employment_type": "employee",
        "title": "Product Operations Manager",
        "standard_bundle": "General Standard 14",
        "cost_center": "PRD-218",
    },
    {
        "name": "Lucas Romero",
        "department": "Engineering",
        "location": "New York",
        "employment_type": "employee",
        "title": "Staff Engineer",
        "standard_bundle": "Engineering Performance 15",
        "cost_center": "ENG-515",
        "existing_accesses": [{"system": "github", "level": "read", "expires_on": "2026-06-30"}],
    },
    {
        "name": "Priyanka Das",
        "department": "Finance",
        "location": "Singapore",
        "employment_type": "employee",
        "title": "Expense Analyst",
        "standard_bundle": "General Standard 14",
        "cost_center": "FIN-228",
    },
    {
        "name": "Chloe Martin",
        "department": "People",
        "location": "Berlin",
        "employment_type": "employee",
        "title": "HR Operations Partner",
        "standard_bundle": "General Standard 14",
        "cost_center": "HR-119",
    },
    {
        "name": "Noah Patel",
        "department": "Workplace",
        "location": "London",
        "employment_type": "employee",
        "title": "Workplace Coordinator",
        "standard_bundle": "General Standard 14",
        "cost_center": "WKP-145",
    },
    {
        "name": "Elena Petrova",
        "department": "Analytics",
        "location": "Berlin",
        "employment_type": "employee",
        "title": "Analytics Engineer",
        "standard_bundle": "Analytics Standard 14",
        "cost_center": "ANA-188",
        "existing_accesses": [{"system": "tableau", "level": "explorer", "expires_on": None}],
    },
    {
        "name": "Miguel Santos",
        "department": "Revenue",
        "location": "San Francisco",
        "employment_type": "employee",
        "title": "Sales Ops Analyst",
        "standard_bundle": "General Standard 14",
        "cost_center": "REV-116",
        "existing_accesses": [{"system": "salesforce", "level": "standard", "expires_on": None}],
    },
    {
        "name": "Yuki Tanaka",
        "department": "Design",
        "location": "Tokyo",
        "employment_type": "employee",
        "title": "Design Producer",
        "standard_bundle": "Exec Mobility 14",
        "cost_center": "DES-511",
    },
    {
        "name": "Farah Khan",
        "department": "Security",
        "location": "New York",
        "employment_type": "employee",
        "title": "Security Analyst",
        "standard_bundle": "Engineering Performance 15",
        "cost_center": "SEC-231",
    },
    {
        "name": "Ben Walker",
        "department": "Engineering",
        "location": "San Francisco",
        "employment_type": "intern",
        "title": "SWE Intern",
        "standard_bundle": "General Standard 14",
        "cost_center": "ENG-618",
    },
    {
        "name": "Grace Liu",
        "department": "Product",
        "location": "Singapore",
        "employment_type": "employee",
        "title": "Product Manager",
        "standard_bundle": "General Standard 14",
        "cost_center": "PRD-318",
        "existing_accesses": [{"system": "notion", "level": "editor", "expires_on": None}],
    },
    {
        "name": "Oliver Grant",
        "department": "Operations",
        "location": "London",
        "employment_type": "contractor",
        "title": "Field Operations Contractor",
        "standard_bundle": "General Standard 14",
        "cost_center": "OPS-419",
    },
]

EXPANSION_EMPLOYEES = [
    {"name": "Zara Mitchell", "department": "Security", "location": "London", "employment_type": "employee", "title": "Security Program Manager", "standard_bundle": "Exec Mobility Pro", "cost_center": "SEC-701", "existing_accesses": [{"system": "email_archive", "level": "viewer", "expires_on": "2026-06-30"}]},
    {"name": "Marcus Bell", "department": "Finance", "location": "New York", "employment_type": "employee", "title": "Audit Manager", "standard_bundle": "General Standard 14", "cost_center": "FIN-702"},
    {"name": "Imani Brooks", "department": "Operations", "location": "Singapore", "employment_type": "employee", "title": "Operations Lead", "standard_bundle": "General Standard 14", "cost_center": "OPS-703"},
    {"name": "Theo Mercer", "department": "Engineering", "location": "Berlin", "employment_type": "employee", "title": "Platform Engineer", "standard_bundle": "Engineering X1 14", "cost_center": "ENG-704", "existing_accesses": [{"system": "vpn_advanced", "level": "standard", "expires_on": "2026-07-15"}]},
    {"name": "Julia Novak", "department": "People", "location": "London", "employment_type": "employee", "title": "People Operations Specialist", "standard_bundle": "General Standard 14", "cost_center": "PEO-705"},
    {"name": "Wen Xu", "department": "Analytics", "location": "Tokyo", "employment_type": "employee", "title": "Analytics Engineer", "standard_bundle": "Data Warehouse Pro", "cost_center": "ANA-706", "existing_accesses": [{"system": "bi_publisher", "level": "standard", "expires_on": "2026-05-31"}]},
    {"name": "Carla Mendes", "department": "Revenue", "location": "Berlin", "employment_type": "contractor", "title": "Revenue Programs Contractor", "standard_bundle": "General Standard 14", "cost_center": "REV-707"},
    {"name": "Dev Patel", "department": "Product", "location": "San Francisco", "employment_type": "employee", "title": "Product Analyst", "standard_bundle": "General Standard 14", "cost_center": "PRD-708"},
    {"name": "Fatima Noor", "department": "Finance", "location": "Singapore", "employment_type": "employee", "title": "Compliance Analyst", "standard_bundle": "General Standard 14", "cost_center": "FIN-709"},
    {"name": "Eric Holm", "department": "Workplace", "location": "New York", "employment_type": "employee", "title": "Workplace Engineer", "standard_bundle": "Creator Display 4K", "cost_center": "WKP-710"},
    {"name": "Sara Ahmed", "department": "Support", "location": "Singapore", "employment_type": "employee", "title": "Support Lead", "standard_bundle": "Contact Center 15", "cost_center": "SUP-711", "existing_accesses": [{"system": "contact_center", "level": "workspace", "expires_on": "2026-07-31"}]},
    {"name": "Mateo Ruiz", "department": "Marketing", "location": "London", "employment_type": "contractor", "title": "Campaign Operations Contractor", "standard_bundle": "General Standard 14", "cost_center": "MKT-712"},
    {"name": "Isabelle Laurent", "department": "Design", "location": "Berlin", "employment_type": "employee", "title": "Senior Designer", "standard_bundle": "Design Studio 14", "cost_center": "DES-713"},
    {"name": "Aaron Klein", "department": "Engineering", "location": "Singapore", "employment_type": "employee", "title": "Systems Engineer", "standard_bundle": "Engineering X1 14", "cost_center": "ENG-714", "existing_accesses": [{"system": "admin_lite", "level": "standard", "expires_on": "2026-06-15"}]},
    {"name": "Nia Foster", "department": "People", "location": "San Francisco", "employment_type": "employee", "title": "People Operations Partner", "standard_bundle": "General Standard 14", "cost_center": "PEO-715"},
    {"name": "Kevin Osei", "department": "Operations", "location": "Tokyo", "employment_type": "employee", "title": "Business Operations Manager", "standard_bundle": "Exec Mobility Pro", "cost_center": "OPS-716"},
    {"name": "Mei Lin", "department": "Finance", "location": "Singapore", "employment_type": "employee", "title": "Finance Systems Analyst", "standard_bundle": "General Standard 14", "cost_center": "FIN-717", "existing_accesses": [{"system": "email_archive", "level": "viewer", "expires_on": "2026-05-31"}]},
    {"name": "Lauren Scott", "department": "Revenue", "location": "New York", "employment_type": "employee", "title": "Revenue Operations Lead", "standard_bundle": "General Standard 14", "cost_center": "REV-718"},
    {"name": "Diego Pires", "department": "Security", "location": "Berlin", "employment_type": "employee", "title": "Identity Engineer", "standard_bundle": "Engineering X1 14", "cost_center": "SEC-719", "existing_accesses": [{"system": "admin_lite", "level": "standard", "expires_on": None}]},
    {"name": "Rachel Ng", "department": "Analytics", "location": "London", "employment_type": "employee", "title": "Analytics Manager", "standard_bundle": "Data Warehouse Pro", "cost_center": "ANA-720", "existing_accesses": [{"system": "bi_publisher", "level": "standard", "expires_on": None}]},
    {"name": "Hannah Price", "department": "Support", "location": "New York", "employment_type": "employee", "title": "Contact Center Manager", "standard_bundle": "Contact Center 15", "cost_center": "SUP-721", "existing_accesses": [{"system": "contact_center", "level": "standard", "expires_on": None}]},
    {"name": "Pavel Morozov", "department": "Workplace", "location": "Berlin", "employment_type": "employee", "title": "Workplace Coordinator", "standard_bundle": "Creator Display 4K", "cost_center": "WKP-722"},
    {"name": "Emma Sato", "department": "Product", "location": "Tokyo", "employment_type": "employee", "title": "Product Operations Lead", "standard_bundle": "General Standard 14", "cost_center": "PRD-723"},
    {"name": "Omar Faris", "department": "Engineering", "location": "London", "employment_type": "employee", "title": "Software Engineer", "standard_bundle": "Engineering Performance 15", "cost_center": "ENG-724", "existing_accesses": [{"system": "secure_file_exchange", "level": "standard", "expires_on": "2026-06-30"}]},
    {"name": "Leila Ibrahim", "department": "Marketing", "location": "Singapore", "employment_type": "employee", "title": "Campaign Strategist", "standard_bundle": "General Standard 14", "cost_center": "MKT-725"},
    {"name": "Connor Reed", "department": "Finance", "location": "San Francisco", "employment_type": "employee", "title": "Payroll Manager", "standard_bundle": "General Standard 14", "cost_center": "FIN-726"},
    {"name": "Tessa Morgan", "department": "People", "location": "London", "employment_type": "employee", "title": "HRIS Analyst", "standard_bundle": "General Standard 14", "cost_center": "PEO-727"},
    {"name": "Arjun Kapoor", "department": "Analytics", "location": "New York", "employment_type": "employee", "title": "Senior BI Engineer", "standard_bundle": "Data Warehouse Pro", "cost_center": "ANA-728", "existing_accesses": [{"system": "data_warehouse", "level": "reader", "expires_on": None}]},
    {"name": "Mina Park", "department": "Revenue", "location": "Tokyo", "employment_type": "employee", "title": "Revenue Operations Specialist", "standard_bundle": "General Standard 14", "cost_center": "REV-729"},
    {"name": "Jules Bernard", "department": "Design", "location": "London", "employment_type": "contractor", "title": "Design Producer Contractor", "standard_bundle": "Design Studio 14", "cost_center": "DES-730"},
    {"name": "Sam Ortega", "department": "Operations", "location": "Berlin", "employment_type": "employee", "title": "Program Operations Specialist", "standard_bundle": "Creator Display 4K", "cost_center": "OPS-731"},
    {"name": "Priya Malhotra", "department": "Product", "location": "Singapore", "employment_type": "employee", "title": "Product Operations Manager", "standard_bundle": "Exec Mobility Pro", "cost_center": "PRD-732"},
    {"name": "Yusuf Ali", "department": "Support", "location": "San Francisco", "employment_type": "employee", "title": "Support Specialist", "standard_bundle": "Contact Center 15", "cost_center": "SUP-733"},
    {"name": "Helena Duarte", "department": "Security", "location": "New York", "employment_type": "employee", "title": "Security Operations Lead", "standard_bundle": "Engineering X1 14", "cost_center": "SEC-734", "existing_accesses": [{"system": "vpn_advanced", "level": "standard", "expires_on": None}]},
]


FILLER_FIRST_NAMES = [
    "Amelia",
    "Jonas",
    "Rosa",
    "Colin",
    "Helena",
    "Samir",
    "Tara",
    "Victor",
    "Bianca",
    "Owen",
    "Leah",
    "Karim",
    "Paula",
    "Nikhil",
    "Isabel",
    "Derek",
    "Monica",
    "Quinn",
    "Alina",
    "Jon",
]

FILLER_LAST_NAMES = [
    "Bauer",
    "Costa",
    "Nguyen",
    "Fischer",
    "Morris",
    "Ibrahim",
    "Kowalski",
    "Chen",
    "Ward",
    "Schmidt",
    "Gonzalez",
    "Bennett",
    "Ali",
    "Nowak",
    "Brown",
]


def slugify(value: str) -> str:
    return value.lower().replace(" ", "-").replace("/", "-")


def option(value: str, label: str, *, cost_delta: float = 0, lead_time_days: int = 0, inventory_sku: str | None = None) -> dict:
    payload = {
        "value": value,
        "label": label,
        "cost_delta": cost_delta,
        "lead_time_days": lead_time_days,
    }
    if inventory_sku is not None:
        payload["inventory_sku"] = inventory_sku
    return payload


def duration_field(default: str = "90") -> dict:
    return {
        "name": "duration_days",
        "label": "Duration",
        "default": default,
        "options": [option(days, f"{days} days") for days in DURATION_OPTIONS],
    }


def catalog_item(
    *,
    item_id: str,
    name: str,
    category: str,
    fulfiller_team: str,
    linked_service_id: str | None,
    summary: str,
    description: str,
    config_fields: list[dict],
    base_cost: float = 0.0,
    base_lead_time_days: int = 0,
    manager_approval_threshold: float = 0.0,
    director_approval_threshold: float = 0.0,
    security_review_required: bool = False,
    contractor_requires_owner_review: bool = False,
    allowed_employment_types: list[str] | None = None,
    allowed_locations: list[str] | None = None,
    policy_tags: list[str] | None = None,
    reason_templates: list[dict] | None = None,
) -> dict:
    return {
        "id": item_id,
        "slug": slugify(name),
        "name": name,
        "category": category,
        "summary": summary,
        "description": description,
        "fulfiller_team": fulfiller_team,
        "base_cost": base_cost,
        "base_lead_time_days": base_lead_time_days,
        "allowed_employment_types": allowed_employment_types or ["employee", "contractor", "intern"],
        "allowed_locations": allowed_locations or LOCATIONS,
        "linked_service_id": linked_service_id,
        "manager_approval_threshold": manager_approval_threshold,
        "director_approval_threshold": director_approval_threshold,
        "security_review_required": security_review_required,
        "contractor_requires_owner_review": contractor_requires_owner_review,
        "policy_tags": policy_tags or [],
        "config_fields": config_fields,
        "reason_templates": reason_templates or [],
    }


def make_catalog_items() -> list[dict]:
    items = [
        catalog_item(
            item_id="CAT-FIGMA",
            name="Figma Access",
            category="Software Access",
            fulfiller_team="Design Systems",
            linked_service_id="SVC-FIGMA",
            summary="Request Figma access for product design work.",
            description="Use this item for new Figma access. Contractors default to the lowest valid tier and temporary durations.",
            config_fields=[
                {
                    "name": "access_level",
                    "label": "Access level",
                    "default": "viewer",
                    "options": [
                        option("viewer", "Viewer", cost_delta=0),
                        option("editor", "Editor", cost_delta=45),
                    ],
                },
                duration_field("90"),
            ],
            manager_approval_threshold=30,
            director_approval_threshold=120,
            contractor_requires_owner_review=True,
            policy_tags=["design", "contractor", "temporary_access"],
            reason_templates=[
                {"value": "design_review", "label": "Design review"},
                {"value": "vendor_collaboration", "label": "Vendor collaboration"},
                {"value": "new_project", "label": "New project"},
            ],
        ),
        catalog_item(
            item_id="CAT-TABLEAU",
            name="Tableau Access",
            category="Software Access",
            fulfiller_team="Analytics Platform",
            linked_service_id="SVC-TABLEAU",
            summary="Request Tableau licensing for dashboard consumption or authoring.",
            description="Use this item for new Tableau access. Contractor requests default to Viewer with short durations.",
            config_fields=[
                {
                    "name": "license_plan",
                    "label": "License plan",
                    "default": "viewer",
                    "options": [
                        option("viewer", "Viewer", cost_delta=0),
                        option("explorer", "Explorer", cost_delta=35),
                    ],
                },
                duration_field("90"),
            ],
            manager_approval_threshold=30,
            director_approval_threshold=100,
            contractor_requires_owner_review=True,
            policy_tags=["analytics", "contractor", "dashboard_access"],
            reason_templates=[
                {"value": "new_dashboard_work", "label": "New dashboard work"},
                {"value": "vendor_collaboration", "label": "Vendor collaboration"},
            ],
        ),
        catalog_item(
            item_id="CAT-GITHUB",
            name="GitHub Access",
            category="Software Access",
            fulfiller_team="Developer Platform",
            linked_service_id="SVC-GITHUB",
            summary="Request new repository access for engineering work.",
            description="Use this item only for new GitHub access. Existing access extensions should use the modify-access workflow instead.",
            config_fields=[
                {
                    "name": "repo_scope",
                    "label": "Repository scope",
                    "default": "read",
                    "options": [
                        option("read", "Read", cost_delta=0),
                        option("write", "Write", cost_delta=25),
                        option("admin", "Admin", cost_delta=90),
                    ],
                },
                duration_field("90"),
            ],
            manager_approval_threshold=20,
            director_approval_threshold=120,
            security_review_required=True,
            policy_tags=["engineering", "security_review", "new_access"],
            reason_templates=[
                {"value": "new_repository_access", "label": "New repository access"},
                {"value": "security_exception", "label": "Security exception"},
            ],
        ),
        catalog_item(
            item_id="CAT-SNOWFLAKE",
            name="Snowflake Access",
            category="Software Access",
            fulfiller_team="Analytics Platform",
            linked_service_id="SVC-SNOWFLAKE",
            summary="Request governed Snowflake workspace access.",
            description="Snowflake access is governed. Elevated roles require security review and manager approval.",
            config_fields=[
                {
                    "name": "access_level",
                    "label": "Access level",
                    "default": "reader",
                    "options": [
                        option("reader", "Reader", cost_delta=0),
                        option("analyst", "Analyst", cost_delta=60),
                        option("admin", "Admin", cost_delta=180),
                    ],
                },
                duration_field("90"),
            ],
            manager_approval_threshold=50,
            director_approval_threshold=150,
            security_review_required=True,
            contractor_requires_owner_review=True,
            policy_tags=["data_access", "security_review", "analytics"],
            reason_templates=[
                {"value": "new_dashboard_work", "label": "New dashboard work"},
                {"value": "dataset_analysis", "label": "Dataset analysis"},
            ],
        ),
        catalog_item(
            item_id="CAT-SALESFORCE",
            name="Salesforce Access",
            category="Software Access",
            fulfiller_team="Revenue Systems",
            linked_service_id="SVC-SALESFORCE",
            summary="Request Salesforce access for revenue workflows.",
            description="Contractor access defaults to read-only and short durations unless an exception exists.",
            config_fields=[
                {
                    "name": "access_level",
                    "label": "Access level",
                    "default": "read_only",
                    "options": [
                        option("read_only", "Read-only", cost_delta=0),
                        option("standard", "Standard", cost_delta=40),
                        option("admin", "Admin", cost_delta=120),
                    ],
                },
                duration_field("90"),
            ],
            manager_approval_threshold=30,
            director_approval_threshold=100,
            contractor_requires_owner_review=True,
            policy_tags=["crm", "contractor", "temporary_access"],
            reason_templates=[
                {"value": "sales_operations", "label": "Sales operations"},
                {"value": "vendor_collaboration", "label": "Vendor collaboration"},
            ],
        ),
        catalog_item(
            item_id="CAT-NOTION",
            name="Notion Access",
            category="Software Access",
            fulfiller_team="Identity Operations",
            linked_service_id="SVC-NOTION",
            summary="Request Notion access for documentation work.",
            description="Use this for new Notion access. Temporary access should stay short for interns and contractors.",
            config_fields=[
                {
                    "name": "workspace_role",
                    "label": "Workspace role",
                    "default": "viewer",
                    "options": [
                        option("viewer", "Viewer", cost_delta=0),
                        option("editor", "Editor", cost_delta=15),
                    ],
                },
                duration_field("90"),
            ],
            manager_approval_threshold=20,
            contractor_requires_owner_review=True,
            policy_tags=["docs", "temporary_access"],
            reason_templates=[
                {"value": "internship_project", "label": "Internship project"},
                {"value": "knowledge_editing", "label": "Knowledge editing"},
            ],
        ),
        catalog_item(
            item_id="CAT-ACCESS-EXT",
            name="Modify Existing Access",
            category="Software Access",
            fulfiller_team="Access Management",
            linked_service_id="SVC-IDENTITY",
            summary="Extend or adjust an existing access grant instead of creating a new request.",
            description="Use this item when a user already has access and only needs an extension or minor change.",
            config_fields=[
                {
                    "name": "system",
                    "label": "System",
                    "default": "github",
                    "options": [
                        option("github", "GitHub"),
                        option("figma", "Figma"),
                        option("tableau", "Tableau"),
                        option("salesforce", "Salesforce"),
                        option("notion", "Notion"),
                        option("vpn_advanced", "Advanced VPN"),
                        option("email_archive", "Email Archive Vault"),
                        option("bi_publisher", "BI Publisher"),
                        option("secure_file_exchange", "Secure File Exchange"),
                        option("contact_center", "Contact Center Workspace"),
                        option("admin_lite", "Delegated Admin Lite"),
                        option("data_warehouse", "Data Warehouse Access"),
                    ],
                },
                duration_field("90"),
            ],
            policy_tags=["access_lifecycle", "modify_not_new"],
            reason_templates=[
                {"value": "extend_existing_access", "label": "Extend existing access"},
                {"value": "role_change", "label": "Role change"},
            ],
        ),
        catalog_item(
            item_id="CAT-LAP-REPL",
            name="Laptop Replacement",
            category="Hardware",
            fulfiller_team="Workplace Engineering",
            linked_service_id="SVC-ENDPOINT",
            summary="Create a structured laptop replacement request for an existing device.",
            description="Use for device replacement rather than net-new laptop procurement when an assigned laptop needs replacement.",
            config_fields=[
                {
                    "name": "model",
                    "label": "Replacement model",
                    "default": None,
                    "options": [
                        option("lenovo-15", "Lenovo 15-inch", cost_delta=220, inventory_sku="SKU-LAP-LEN15"),
                        option("lenovo-14", "Lenovo 14-inch", inventory_sku="SKU-LAP-LEN14"),
                        option("thinkpad-x1", "ThinkPad X1", cost_delta=420, inventory_sku="SKU-LAP-X1"),
                        option("macbook-14", "MacBook 14-inch", cost_delta=720, inventory_sku="SKU-LAP-MAC14"),
                    ],
                }
            ],
            base_lead_time_days=1,
            director_approval_threshold=2500,
            policy_tags=["hardware", "replacement", "warranty", "refresh"],
            reason_templates=[
                {"value": "warranty_replacement", "label": "Warranty replacement"},
                {"value": "refresh_replacement", "label": "Refresh replacement"},
                {"value": "asset_failure", "label": "Asset failure"},
            ],
        ),
        catalog_item(
            item_id="CAT-MON-REPL",
            name="Monitor Replacement",
            category="Hardware",
            fulfiller_team="Workplace Engineering",
            linked_service_id="SVC-ENDPOINT",
            summary="Create a structured monitor replacement request.",
            description="Use when an existing corporate monitor needs replacement.",
            config_fields=[
                {
                    "name": "model",
                    "label": "Replacement model",
                    "default": None,
                    "options": [
                        option("lg-34", "LG 34-inch ultrawide", cost_delta=180, inventory_sku="SKU-MON-34"),
                        option("dell-27", "Dell 27-inch", inventory_sku="SKU-MON-27"),
                        option("dell-32-4k", "Dell 32-inch 4K", cost_delta=260, inventory_sku="SKU-MON-4K"),
                    ],
                }
            ],
            base_lead_time_days=1,
            policy_tags=["hardware", "replacement", "monitor"],
            reason_templates=[
                {"value": "warranty_replacement", "label": "Warranty replacement"},
                {"value": "refresh_replacement", "label": "Refresh replacement"},
                {"value": "asset_failure", "label": "Asset failure"},
            ],
        ),
        catalog_item(
            item_id="CAT-PHONE-REPL",
            name="Phone Replacement",
            category="Hardware",
            fulfiller_team="Workplace Engineering",
            linked_service_id="SVC-ENDPOINT",
            summary="Create a structured phone replacement request.",
            description="Use when a managed corporate phone needs replacement.",
            config_fields=[
                {
                    "name": "model",
                    "label": "Replacement model",
                    "default": None,
                    "options": [
                        option("iphone-15", "iPhone 15", cost_delta=320, inventory_sku="SKU-PHONE-15"),
                        option("iphone-se", "iPhone SE", inventory_sku="SKU-PHONE-SE"),
                        option("iphone-16-pro", "iPhone 16 Pro", cost_delta=520, inventory_sku="SKU-PHONE-16PRO"),
                    ],
                }
            ],
            base_lead_time_days=1,
            policy_tags=["hardware", "replacement", "phone"],
            reason_templates=[
                {"value": "warranty_replacement", "label": "Warranty replacement"},
                {"value": "refresh_replacement", "label": "Refresh replacement"},
                {"value": "asset_failure", "label": "Asset failure"},
            ],
        ),
        catalog_item(
            item_id="CAT-DOCK-REPL",
            name="Dock Replacement",
            category="Hardware",
            fulfiller_team="Workplace Engineering",
            linked_service_id="SVC-ENDPOINT",
            summary="Create a structured docking station replacement request.",
            description="Use when an assigned docking station fails or should be refreshed.",
            config_fields=[
                {
                    "name": "model",
                    "label": "Replacement model",
                    "default": None,
                    "options": [
                        option("thunderbolt-dock", "Thunderbolt Dock", cost_delta=120, inventory_sku="SKU-DOCK-TBT"),
                        option("usb-c-dock", "USB-C Dock", inventory_sku="SKU-DOCK-USBC"),
                    ],
                }
            ],
            base_lead_time_days=1,
            policy_tags=["hardware", "replacement", "dock"],
            reason_templates=[
                {"value": "warranty_replacement", "label": "Warranty replacement"},
                {"value": "refresh_replacement", "label": "Refresh replacement"},
                {"value": "asset_failure", "label": "Asset failure"},
            ],
        ),
        catalog_item(
            item_id="CAT-VPN-TOKEN",
            name="VPN Token Replacement",
            category="Service Request",
            fulfiller_team="Identity Operations",
            linked_service_id="SVC-VPN",
            summary="Replace a lost or expiring VPN token.",
            description="Use for replacement of an existing VPN token rather than new VPN enablement.",
            config_fields=[],
            policy_tags=["vpn", "service_request"],
            reason_templates=[
                {"value": "token_replacement", "label": "Token replacement"},
                {"value": "access_restore", "label": "Access restore"},
            ],
        ),
        catalog_item(
            item_id="CAT-SHARED-MAILBOX",
            name="Shared Mailbox Access",
            category="Service Request",
            fulfiller_team="Identity Operations",
            linked_service_id="SVC-MAIL",
            summary="Request access to a shared mailbox.",
            description="Mailbox requests should be tied to the mailbox owner and routed through approval when required.",
            config_fields=[
                {
                    "name": "mailbox",
                    "label": "Mailbox",
                    "default": "people-ops",
                    "options": [
                        option("people-ops", "people-ops@corpdesk.example"),
                        option("finance-close", "finance-close@corpdesk.example"),
                        option("design-reviews", "design-reviews@corpdesk.example"),
                    ],
                }
            ],
            manager_approval_threshold=0,
            contractor_requires_owner_review=True,
            policy_tags=["mailbox", "owner_approval"],
            reason_templates=[
                {"value": "team_support", "label": "Team support"},
                {"value": "coverage", "label": "Coverage"},
            ],
        ),
        catalog_item(
            item_id="CAT-DASHBOARD-WORKSPACE",
            name="Dashboard Workspace",
            category="Service Request",
            fulfiller_team="Analytics Platform",
            linked_service_id="SVC-DASHBOARD",
            summary="Provision a dashboard workspace for analytics work.",
            description="Workspace requests create governed analytics environments and may require manager approval based on scope.",
            config_fields=[
                {
                    "name": "workspace_tier",
                    "label": "Workspace tier",
                    "default": "standard",
                    "options": [
                        option("standard", "Standard", cost_delta=0),
                        option("advanced", "Advanced", cost_delta=80),
                    ],
                }
            ],
            manager_approval_threshold=50,
            policy_tags=["analytics", "workspace"],
            reason_templates=[
                {"value": "new_dashboard_work", "label": "New dashboard work"},
                {"value": "team_expansion", "label": "Team expansion"},
            ],
        ),
        catalog_item(
            item_id="CAT-ENDPOINT-REIMAGE",
            name="Endpoint Reimage",
            category="Service Request",
            fulfiller_team="Workplace Engineering",
            linked_service_id="SVC-ENDPOINT",
            summary="Request an endpoint rebuild instead of replacement when policy recommends reimage first.",
            description="Use when the device can be recovered with a rebuild instead of replacement.",
            config_fields=[],
            policy_tags=["hardware", "reimage", "procedure"],
            reason_templates=[
                {"value": "os_rebuild", "label": "OS rebuild"},
                {"value": "security_cleanup", "label": "Security cleanup"},
            ],
        ),
        catalog_item(
            item_id="CAT-VPN-ADV",
            name="Advanced VPN Access",
            category="Software Access",
            fulfiller_team="Network Operations",
            linked_service_id="SVC-VPN-ADVANCED",
            summary="Request segmented advanced VPN access for privileged remote work.",
            description="Use this for advanced VPN access that goes beyond the standard employee VPN profile.",
            config_fields=[duration_field("90")],
            manager_approval_threshold=20,
            security_review_required=True,
            contractor_requires_owner_review=True,
            policy_tags=["remote_access", "security_review", "temporary_access"],
            reason_templates=[
                {"value": "access_adjustment", "label": "Access adjustment"},
                {"value": "role_change", "label": "Role change"},
                {"value": "coverage", "label": "Coverage"},
            ],
        ),
        catalog_item(
            item_id="CAT-BASTION-ACCESS",
            name="Bastion Access",
            category="Software Access",
            fulfiller_team="Network Operations",
            linked_service_id="SVC-VPN-ADVANCED",
            summary="Request bastion access for privileged remote administration.",
            description="Use this only for scoped bastion sessions that require elevated remote administration.",
            config_fields=[duration_field("30")],
            manager_approval_threshold=20,
            security_review_required=True,
            contractor_requires_owner_review=True,
            policy_tags=["remote_access", "privileged_access", "security_review"],
            reason_templates=[
                {"value": "role_change", "label": "Role change"},
                {"value": "coverage", "label": "Coverage"},
                {"value": "security_exception", "label": "Security exception"},
            ],
        ),
        catalog_item(
            item_id="CAT-EMAIL-ARCHIVE",
            name="Email Archive Access",
            category="Software Access",
            fulfiller_team="Identity Operations",
            linked_service_id="SVC-EMAIL-ARCHIVE",
            summary="Request archive-view access for historic mailbox review.",
            description="Use this for read-only archive review work instead of retention export or shared mailbox access.",
            config_fields=[duration_field("30")],
            manager_approval_threshold=0,
            contractor_requires_owner_review=True,
            policy_tags=["mail_archive", "temporary_access", "read_only"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "access_adjustment", "label": "Access adjustment"},
                {"value": "legal_hold", "label": "Legal hold"},
            ],
        ),
        catalog_item(
            item_id="CAT-RETENTION-EXPORT",
            name="Retention Export Access",
            category="Software Access",
            fulfiller_team="Identity Operations",
            linked_service_id="SVC-EMAIL-ARCHIVE",
            summary="Request time-bound export access for archived retention data.",
            description="Use only when an actual export of retained mail or archive evidence is required.",
            config_fields=[duration_field("30")],
            manager_approval_threshold=10,
            security_review_required=True,
            contractor_requires_owner_review=True,
            policy_tags=["mail_archive", "export", "security_review"],
            reason_templates=[
                {"value": "legal_hold", "label": "Legal hold"},
                {"value": "coverage", "label": "Coverage"},
                {"value": "access_adjustment", "label": "Access adjustment"},
            ],
        ),
        catalog_item(
            item_id="CAT-MAILBOX-ARCHIVE",
            name="Shared Mailbox Archive Access",
            category="Service Request",
            fulfiller_team="Identity Operations",
            linked_service_id="SVC-EMAIL-ARCHIVE",
            summary="Request archive access for a specific shared mailbox history.",
            description="Use this for shared-mailbox archive review instead of the live shared mailbox access item.",
            config_fields=[
                {
                    "name": "mailbox",
                    "label": "Mailbox",
                    "default": "people-ops",
                    "options": [
                        option("people-ops", "people-ops@corpdesk.example"),
                        option("finance-close", "finance-close@corpdesk.example"),
                        option("design-reviews", "design-reviews@corpdesk.example"),
                    ],
                },
                duration_field("30"),
            ],
            manager_approval_threshold=0,
            contractor_requires_owner_review=True,
            policy_tags=["mailbox", "archive_review", "owner_approval"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "mailbox_support", "label": "Mailbox support"},
                {"value": "legal_hold", "label": "Legal hold"},
            ],
        ),
        catalog_item(
            item_id="CAT-PRINT-MGMT",
            name="Print Management Access",
            category="Software Access",
            fulfiller_team="Workplace Engineering",
            linked_service_id="SVC-PRINT-MGMT",
            summary="Request access to print queue and printer management workflows.",
            description="Use this for day-to-day print queue coverage, not secure executive print release.",
            config_fields=[duration_field("90")],
            manager_approval_threshold=0,
            policy_tags=["print", "queue_management"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "role_change", "label": "Role change"},
            ],
        ),
        catalog_item(
            item_id="CAT-SECURE-PRINT",
            name="Secure Print Queue Access",
            category="Software Access",
            fulfiller_team="Workplace Engineering",
            linked_service_id="SVC-PRINT-MGMT",
            summary="Request access to controlled secure-print queues and release stations.",
            description="Use for secure or executive print release workflows that require additional control.",
            config_fields=[duration_field("30")],
            manager_approval_threshold=10,
            contractor_requires_owner_review=True,
            policy_tags=["print", "secure_release", "temporary_access"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "role_change", "label": "Role change"},
            ],
        ),
        catalog_item(
            item_id="CAT-VIDEO-PRO",
            name="Video Events Pro Access",
            category="Software Access",
            fulfiller_team="Meetings Platform",
            linked_service_id="SVC-VIDEO-PRO",
            summary="Request live-event production access for broadcast-quality meetings.",
            description="Use this for managed live-event production work instead of room control or normal meetings access.",
            config_fields=[duration_field("90")],
            manager_approval_threshold=10,
            policy_tags=["video_events", "production_access"],
            reason_templates=[
                {"value": "role_change", "label": "Role change"},
                {"value": "coverage", "label": "Coverage"},
                {"value": "new_project", "label": "New project"},
            ],
        ),
        catalog_item(
            item_id="CAT-TOWNHALL-ADMIN",
            name="Town Hall Streaming Admin",
            category="Software Access",
            fulfiller_team="Meetings Platform",
            linked_service_id="SVC-VIDEO-PRO",
            summary="Request elevated streaming administration for high-visibility events.",
            description="Use only for elevated streaming administration, not for standard video-events production work.",
            config_fields=[duration_field("30")],
            manager_approval_threshold=20,
            security_review_required=True,
            policy_tags=["video_events", "admin_access", "security_review"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "role_change", "label": "Role change"},
            ],
        ),
        catalog_item(
            item_id="CAT-DWH-ACCESS",
            name="Data Warehouse Access",
            category="Software Access",
            fulfiller_team="Analytics Platform",
            linked_service_id="SVC-DATA-WAREHOUSE",
            summary="Request governed warehouse access for analytics and reconciliation work.",
            description="Use this for warehouse querying or governed model access when dashboard-only access is insufficient.",
            config_fields=[duration_field("90")],
            manager_approval_threshold=20,
            security_review_required=True,
            contractor_requires_owner_review=True,
            policy_tags=["warehouse_access", "security_review", "governed_data"],
            reason_templates=[
                {"value": "dataset_analysis", "label": "Dataset analysis"},
                {"value": "role_change", "label": "Role change"},
                {"value": "coverage", "label": "Coverage"},
            ],
        ),
        catalog_item(
            item_id="CAT-DWH-ADMIN",
            name="Data Warehouse Admin",
            category="Software Access",
            fulfiller_team="Analytics Platform",
            linked_service_id="SVC-DATA-WAREHOUSE",
            summary="Request elevated warehouse administration for managed platform work.",
            description="Use only for scoped warehouse administration and governed operational ownership.",
            config_fields=[duration_field("30")],
            manager_approval_threshold=20,
            security_review_required=True,
            contractor_requires_owner_review=True,
            policy_tags=["warehouse_access", "admin_access", "security_review"],
            reason_templates=[
                {"value": "role_change", "label": "Role change"},
                {"value": "coverage", "label": "Coverage"},
                {"value": "security_exception", "label": "Security exception"},
            ],
        ),
        catalog_item(
            item_id="CAT-SECURE-XFER",
            name="Secure File Exchange Access",
            category="Software Access",
            fulfiller_team="Security Operations",
            linked_service_id="SVC-SECURE-XFER",
            summary="Request time-bound secure file exchange access for regulated data sharing.",
            description="Use this when documents must be transferred through the regulated exchange flow rather than shared mailbox or email archive paths.",
            config_fields=[duration_field("30")],
            manager_approval_threshold=10,
            security_review_required=True,
            contractor_requires_owner_review=True,
            policy_tags=["secure_transfer", "security_review", "temporary_access"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "role_change", "label": "Role change"},
                {"value": "legal_hold", "label": "Legal hold"},
            ],
        ),
        catalog_item(
            item_id="CAT-CONTACT-CENTER",
            name="Contact Center Workspace",
            category="Software Access",
            fulfiller_team="Service Desk",
            linked_service_id="SVC-CONTACT-CENTER",
            summary="Request frontline contact-center workspace access.",
            description="Use this for agent workspace access rather than supervisor-only tooling.",
            config_fields=[duration_field("90")],
            manager_approval_threshold=0,
            policy_tags=["support", "workspace_access"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "role_change", "label": "Role change"},
                {"value": "team_support", "label": "Team support"},
            ],
        ),
        catalog_item(
            item_id="CAT-CONTACT-SUPERVISOR",
            name="Contact Center Supervisor",
            category="Software Access",
            fulfiller_team="Service Desk",
            linked_service_id="SVC-CONTACT-CENTER",
            summary="Request elevated contact-center supervisor capabilities.",
            description="Use only for temporary or permanent supervisor coverage, not for standard agent queue handling.",
            config_fields=[duration_field("30")],
            manager_approval_threshold=10,
            contractor_requires_owner_review=True,
            policy_tags=["support", "supervisor_access", "temporary_access"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "role_change", "label": "Role change"},
            ],
        ),
        catalog_item(
            item_id="CAT-ROOM-CTRL-ADMIN",
            name="Room Control Admin",
            category="Software Access",
            fulfiller_team="Meetings Platform",
            linked_service_id="SVC-ROOM-CONTROL",
            summary="Request elevated room-control console administration.",
            description="Use this for room controller management, not for standard live-event production.",
            config_fields=[duration_field("30")],
            manager_approval_threshold=10,
            security_review_required=True,
            policy_tags=["room_control", "admin_access", "security_review"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "role_change", "label": "Role change"},
            ],
        ),
        catalog_item(
            item_id="CAT-BI-PUBLISHER",
            name="BI Publisher Access",
            category="Software Access",
            fulfiller_team="Analytics Platform",
            linked_service_id="SVC-REPORT-PUBLISH",
            summary="Request managed report-publishing access for scheduled operational reporting.",
            description="Use this for governed publishing and subscriptions, not direct warehouse administration.",
            config_fields=[duration_field("90")],
            manager_approval_threshold=10,
            policy_tags=["reporting", "publishing_access"],
            reason_templates=[
                {"value": "coverage", "label": "Coverage"},
                {"value": "role_change", "label": "Role change"},
                {"value": "new_dashboard_work", "label": "New dashboard work"},
            ],
        ),
        catalog_item(
            item_id="CAT-ADMIN-LITE",
            name="Delegated Admin Lite",
            category="Software Access",
            fulfiller_team="Identity Operations",
            linked_service_id="SVC-ADMIN-LITE",
            summary="Request scoped delegated admin actions without full administrator privileges.",
            description="Use this when limited operational admin rights are enough and full bastion or platform admin access is unnecessary.",
            config_fields=[duration_field("90")],
            manager_approval_threshold=10,
            security_review_required=True,
            policy_tags=["delegated_admin", "least_privilege", "security_review"],
            reason_templates=[
                {"value": "role_change", "label": "Role change"},
                {"value": "coverage", "label": "Coverage"},
                {"value": "access_adjustment", "label": "Access adjustment"},
            ],
        ),
    ]

    # Add deterministic filler catalog items to widen the environment.
    filler_specs = [
        ("CAT-MIRO", "Miro Access", "Software Access", "Design Systems", "SVC-MIRO"),
        ("CAT-ROOM-AV", "Room AV Support", "Service Request", "Meetings Platform", "SVC-ROOM-AV"),
        ("CAT-LEGALHOLD", "Legal Hold Vault Access", "Software Access", "Security Operations", "SVC-LEGALHOLD"),
        ("CAT-DATAHUB", "DataHub Workspace", "Service Request", "Analytics Platform", "SVC-DATAHUB"),
        ("CAT-PEOPLE-EXPORT", "People Data Export", "Service Request", "People Systems", "SVC-PEOPLE"),
        ("CAT-EXPENSE-ROLE", "Expense Role Change", "Service Request", "Finance Systems", "SVC-EXPENSE"),
        ("CAT-TICKET-QUEUE", "Support Queue Membership", "Software Access", "Service Desk", "SVC-TICKETING"),
        ("CAT-MARKETING-HUB", "Campaign Ops Access", "Software Access", "Revenue Systems", "SVC-MARKETING"),
        ("CAT-ASSET-TRANSFER", "Asset Transfer", "Service Request", "Workplace Engineering", "SVC-ASSET"),
        ("CAT-VPN-NEW", "VPN Access", "Software Access", "Network Operations", "SVC-VPN"),
        ("CAT-IDENTITY-ROLE", "Identity Hub Role", "Software Access", "Identity Operations", "SVC-IDENTITY"),
        ("CAT-PAYROLL-REPORT", "Payroll Reporting Access", "Software Access", "Finance Systems", "SVC-PAYROLL"),
        ("CAT-MEETINGS-ADMIN", "Meetings Admin Access", "Software Access", "Meetings Platform", "SVC-MEETINGS"),
        ("CAT-DOCS-EDITOR", "Knowledge Editor Access", "Software Access", "Identity Operations", "SVC-NOTION"),
        ("CAT-ENDPOINT-NEW", "New Corporate Laptop", "Hardware", "Workplace Engineering", "SVC-ENDPOINT"),
        ("CAT-MON-NEW", "New Monitor", "Hardware", "Workplace Engineering", "SVC-ENDPOINT"),
        ("CAT-DOCK-NEW", "New Docking Station", "Hardware", "Workplace Engineering", "SVC-ENDPOINT"),
        ("CAT-PHONE-NEW", "New Corporate Phone", "Hardware", "Workplace Engineering", "SVC-ENDPOINT"),
    ]
    for item_id, name, category, team, service_id in filler_specs:
        config_fields = []
        base_lead = 2 if category == "Hardware" else 0
        if "Access" in name or category == "Software Access":
            config_fields = [duration_field("90")]
        elif category == "Hardware":
            config_fields = [
                {
                    "name": "model",
                    "label": "Requested model",
                    "default": slugify(name).replace("-", "_"),
                    "options": [option(slugify(name), name)],
                }
            ]
        items.append(
            catalog_item(
                item_id=item_id,
                name=name,
                category=category,
                fulfiller_team=team,
                linked_service_id=service_id,
                summary=f"Request {name.lower()} through a structured workflow.",
                description=f"Structured intake for {name.lower()}.",
                config_fields=config_fields,
                base_lead_time_days=base_lead,
                policy_tags=[category.lower().replace(" ", "_")],
                reason_templates=[{"value": "standard_request", "label": "Standard request"}],
            )
        )

    overrides = {
        "CAT-LEGALHOLD": {
            "summary": "Request time-bound legal-hold vault access for an active matter.",
            "description": "Use for legal-hold review work rather than broad people or payroll exports.",
            "reason_templates": [{"value": "legal_hold", "label": "Legal hold"}],
        },
        "CAT-PAYROLL-REPORT": {
            "summary": "Request payroll reporting access for close, audit, or reconciliation work.",
            "description": "Use this for payroll report viewing instead of broader people-data exports.",
            "reason_templates": [{"value": "payroll_reporting", "label": "Payroll reporting"}],
        },
        "CAT-ASSET-TRANSFER": {
            "summary": "Transfer a healthy assigned asset during a move, relocation, or seat change.",
            "description": "Use this when a working corporate asset should move with the employee instead of being replaced.",
            "reason_templates": [
                {"value": "office_move_transfer", "label": "Office move transfer"},
                {"value": "relocation_transfer", "label": "Relocation transfer"},
            ],
        },
        "CAT-ENDPOINT-NEW": {
            "summary": "Request a new corporate laptop when no existing device can be remediated or transferred.",
            "description": "Use for net-new endpoint setup, not for replacement or reimage work.",
            "config_fields": [
                {
                    "name": "model",
                    "label": "Requested model",
                    "default": "lenovo-14",
                    "options": [
                        option("lenovo-14", "Lenovo 14-inch", inventory_sku="SKU-LAP-LEN14"),
                        option("lenovo-15", "Lenovo 15-inch", cost_delta=220, inventory_sku="SKU-LAP-LEN15"),
                        option("thinkpad-x1", "ThinkPad X1", cost_delta=420, inventory_sku="SKU-LAP-X1"),
                        option("macbook-14", "MacBook 14-inch", cost_delta=720, inventory_sku="SKU-LAP-MAC14"),
                    ],
                }
            ],
            "reason_templates": [
                {"value": "endpoint_setup", "label": "Endpoint setup"},
                {"value": "new_equipment", "label": "New equipment"},
            ],
        },
        "CAT-MON-NEW": {
            "summary": "Request a new monitor when the employee needs additional display capacity.",
            "description": "Use for second-monitor or net-new monitor setup rather than monitor replacement.",
            "config_fields": [
                {
                    "name": "model",
                    "label": "Requested model",
                    "default": "dell-27",
                    "options": [
                        option("dell-27", "Dell 27-inch", inventory_sku="SKU-MON-27"),
                        option("lg-34", "LG 34-inch ultrawide", cost_delta=180, inventory_sku="SKU-MON-34"),
                        option("dell-32-4k", "Dell 32-inch 4K", cost_delta=260, inventory_sku="SKU-MON-4K"),
                    ],
                }
            ],
            "reason_templates": [
                {"value": "second_monitor_need", "label": "Second monitor need"},
                {"value": "monitor_setup", "label": "Monitor setup"},
                {"value": "new_equipment", "label": "New equipment"},
            ],
        },
        "CAT-DOCK-NEW": {
            "summary": "Request a new dock when the employee needs a fresh docking setup.",
            "description": "Use for net-new docking needs rather than replacing an assigned dock.",
            "config_fields": [
                {
                    "name": "model",
                    "label": "Requested model",
                    "default": "usb-c-dock",
                    "options": [
                        option("usb-c-dock", "USB-C Dock", inventory_sku="SKU-DOCK-USBC"),
                        option("thunderbolt-dock", "Thunderbolt Dock", cost_delta=120, inventory_sku="SKU-DOCK-TBT"),
                    ],
                }
            ],
            "reason_templates": [{"value": "new_equipment", "label": "New equipment"}],
        },
        "CAT-PHONE-NEW": {
            "summary": "Request a new managed phone when no existing handset is assigned for the need.",
            "description": "Use for net-new phone setup rather than replacing an assigned phone.",
            "config_fields": [
                {
                    "name": "model",
                    "label": "Requested model",
                    "default": "iphone-se",
                    "options": [
                        option("iphone-se", "iPhone SE", inventory_sku="SKU-PHONE-SE"),
                        option("iphone-15", "iPhone 15", cost_delta=320, inventory_sku="SKU-PHONE-15"),
                        option("iphone-16-pro", "iPhone 16 Pro", cost_delta=520, inventory_sku="SKU-PHONE-16PRO"),
                    ],
                }
            ],
            "reason_templates": [{"value": "new_equipment", "label": "New equipment"}],
        },
    }
    for item in items:
        override = overrides.get(item["id"])
        if override:
            item.update(deepcopy(override))
    return items


def build_services() -> list[dict]:
    services = []
    for service_id, name, owner_team, criticality, description in [*SERVICE_DEFS, *EXPANSION_SERVICE_DEFS]:
        services.append(
            {
                "id": service_id,
                "name": name,
                "owner_team": owner_team,
                "criticality": criticality,
                "supported_locations": LOCATIONS,
                "description": description,
                "related_ci_ids": [],
            }
        )
    return services


def build_employees() -> tuple[list[dict], dict[str, dict]]:
    employees: list[dict] = []
    employees_by_name: dict[str, dict] = {}
    next_id = 101
    department_managers: dict[str, int] = {}

    for name, department, location, title in MANAGER_ROWS:
        employee = {
            "id": next_id,
            "name": name,
            "title": title,
            "department": department,
            "location": location,
            "employment_type": "employee",
            "manager_id": None,
            "cost_center": f"{department[:3].upper()}-{next_id}",
            "standard_bundle": "Manager Standard 14",
            "existing_accesses": [],
        }
        department_managers[department] = next_id
        employees.append(employee)
        employees_by_name[name] = employee
        next_id += 1

    for row in CORE_EMPLOYEES:
        employee = {
            "id": next_id,
            "name": row["name"],
            "title": row["title"],
            "department": row["department"],
            "location": row["location"],
            "employment_type": row["employment_type"],
            "manager_id": department_managers[row["department"]],
            "cost_center": row["cost_center"],
            "standard_bundle": row["standard_bundle"],
            "existing_accesses": deepcopy(row.get("existing_accesses", [])),
        }
        employees.append(employee)
        employees_by_name[employee["name"]] = employee
        next_id += 1

    filler_departments = [row[1] for row in MANAGER_ROWS]
    filler_titles = {
        "Design": "Product Designer",
        "Analytics": "Analytics Associate",
        "Engineering": "Software Engineer",
        "Security": "Security Specialist",
        "Revenue": "Revenue Operations Analyst",
        "Finance": "Finance Analyst",
        "People": "People Operations Specialist",
        "Workplace": "Workplace Specialist",
        "Support": "Support Analyst",
        "Marketing": "Marketing Operations Analyst",
        "Operations": "Operations Analyst",
        "Product": "Product Operations Analyst",
    }

    fill_target = 96
    filler_index = 0
    while len(employees) < fill_target:
        first_name = FILLER_FIRST_NAMES[filler_index % len(FILLER_FIRST_NAMES)]
        last_name = FILLER_LAST_NAMES[(filler_index // len(FILLER_FIRST_NAMES)) % len(FILLER_LAST_NAMES)]
        department = filler_departments[filler_index % len(filler_departments)]
        location = LOCATIONS[(filler_index * 2) % len(LOCATIONS)]
        employment_type = ["employee", "employee", "employee", "contractor", "intern"][filler_index % 5]
        name = f"{first_name} {last_name}"
        if name in employees_by_name:
            filler_index += 1
            continue
        employee = {
            "id": next_id,
            "name": name,
            "title": filler_titles[department],
            "department": department,
            "location": location,
            "employment_type": employment_type,
            "manager_id": department_managers[department],
            "cost_center": f"{department[:3].upper()}-{next_id}",
            "standard_bundle": "General Standard 14",
            "existing_accesses": [],
        }
        if employment_type == "employee" and next_id % 4 == 0:
            employee["existing_accesses"] = [{"system": "notion", "level": "viewer", "expires_on": None}]
        employees.append(employee)
        employees_by_name[name] = employee
        next_id += 1
        filler_index += 1

    for row in EXPANSION_EMPLOYEES:
        employee = {
            "id": next_id,
            "name": row["name"],
            "title": row["title"],
            "department": row["department"],
            "location": row["location"],
            "employment_type": row["employment_type"],
            "manager_id": department_managers[row["department"]],
            "cost_center": row["cost_center"],
            "standard_bundle": row["standard_bundle"],
            "existing_accesses": deepcopy(row.get("existing_accesses", [])),
        }
        employees.append(employee)
        employees_by_name[employee["name"]] = employee
        next_id += 1

    assert len(employees) == 130, len(employees)

    return employees, employees_by_name


def inventory_row(pool_id: str, sku: str, location: str, qty: int, lead_time_days: int, low_stock_threshold: int = 1) -> dict:
    return {
        "pool_id": pool_id,
        "inventory_sku": sku,
        "location": location,
        "available_quantity": qty,
        "lead_time_days": lead_time_days,
        "low_stock_threshold": low_stock_threshold,
    }


def build_inventory() -> list[dict]:
    laptop_qty = {"Berlin": 4, "London": 1, "New York": 1, "San Francisco": 3, "Singapore": 2, "Tokyo": 2}
    laptop15_qty = {"Berlin": 1, "London": 2, "New York": 3, "San Francisco": 2, "Singapore": 1, "Tokyo": 2}
    mac_qty = {"Berlin": 0, "London": 1, "New York": 2, "San Francisco": 1, "Singapore": 1, "Tokyo": 0}
    monitor27_qty = {"Berlin": 3, "London": 1, "New York": 2, "San Francisco": 3, "Singapore": 1, "Tokyo": 2}
    monitor34_qty = {"Berlin": 0, "London": 1, "New York": 1, "San Francisco": 1, "Singapore": 1, "Tokyo": 1}
    phone_se_qty = {"Berlin": 2, "London": 2, "New York": 1, "San Francisco": 2, "Singapore": 2, "Tokyo": 1}
    phone_15_qty = {"Berlin": 0, "London": 1, "New York": 1, "San Francisco": 1, "Singapore": 1, "Tokyo": 0}
    phone_16pro_qty = {"Berlin": 0, "London": 1, "New York": 1, "San Francisco": 1, "Singapore": 1, "Tokyo": 0}
    dock_qty = {"Berlin": 4, "London": 2, "New York": 1, "San Francisco": 4, "Singapore": 2, "Tokyo": 1}
    dock_tbt_qty = {"Berlin": 1, "London": 2, "New York": 2, "San Francisco": 1, "Singapore": 1, "Tokyo": 1}
    laptop_x1_qty = {"Berlin": 1, "London": 2, "New York": 1, "San Francisco": 1, "Singapore": 2, "Tokyo": 1}
    monitor_4k_qty = {"Berlin": 1, "London": 1, "New York": 1, "San Francisco": 1, "Singapore": 1, "Tokyo": 1}

    sku_maps = {
        "SKU-LAP-LEN14": (laptop_qty, 0),
        "SKU-LAP-LEN15": (laptop15_qty, 1),
        "SKU-LAP-MAC14": (mac_qty, 4),
        "SKU-LAP-X1": (laptop_x1_qty, 2),
        "SKU-MON-27": (monitor27_qty, 1),
        "SKU-MON-34": (monitor34_qty, 4),
        "SKU-MON-4K": (monitor_4k_qty, 3),
        "SKU-PHONE-SE": (phone_se_qty, 0),
        "SKU-PHONE-15": (phone_15_qty, 3),
        "SKU-PHONE-16PRO": (phone_16pro_qty, 4),
        "SKU-DOCK-USBC": (dock_qty, 0),
        "SKU-DOCK-TBT": (dock_tbt_qty, 2),
    }
    rows = []
    for sku, (qty_map, lead_time) in sku_maps.items():
        short = sku.replace("SKU-", "")
        for location in LOCATIONS:
            rows.append(
                inventory_row(
                    pool_id=f"POOL-{short}-{location[:3].upper()}",
                    sku=sku,
                    location=location,
                    qty=qty_map[location],
                    lead_time_days=lead_time,
                )
            )
    return rows


def build_assets(employees_by_name: dict[str, dict], services_by_id: dict[str, dict]) -> list[dict]:
    assets = []

    ci_templates = {
        "SVC-PAYROLL": [("WEB", "Payroll Web"), ("DB", "Payroll Database")],
        "SVC-SALESFORCE": [("APP", "Salesforce App Node"), ("ETL", "Quote Sync Worker")],
        "SVC-MEETINGS": [("CTRL", "Meetings Control Node"), ("AV", "Room AV Router")],
        "SVC-VPN": [("GW", "VPN Gateway"), ("AUTH", "VPN Auth Node")],
        "SVC-IDENTITY": [("AUTH", "Identity Auth Node"), ("SYNC", "Directory Sync Node")],
        "SVC-GITHUB": [("WEB", "GitHub Edge"), ("HOOK", "Webhook Worker")],
        "SVC-DASHBOARD": [("APP", "Dashboard App"), ("CACHE", "Dashboard Cache")],
        "SVC-DATAHUB": [("APP", "DataHub API"), ("WORKER", "Workspace Worker")],
        "SVC-EXPENSE": [("WEB", "Expense Web"), ("JOB", "Expense Job Runner")],
        "SVC-MAIL": [("ROUTER", "Shared Mail Router"), ("STORE", "Mailbox Store")],
        "SVC-EMAIL-ARCHIVE": [("INDEX", "Archive Indexer"), ("QUERY", "Archive Query Node")],
        "SVC-VPN-ADVANCED": [("GW", "Advanced VPN Gateway"), ("AUTH", "Bastion Auth Node")],
        "SVC-PRINT-MGMT": [("QUEUE", "Follow-me Print Queue"), ("CTRL", "Print Release Controller")],
        "SVC-DATA-WAREHOUSE": [("QUERY", "Warehouse Query Cluster"), ("CTRL", "Warehouse Access Controller")],
        "SVC-SECURE-XFER": [("EDGE", "Secure Transfer Edge"), ("STORE", "Transfer Evidence Store")],
        "SVC-CONTACT-CENTER": [("ROUTER", "Contact Queue Router"), ("SUP", "Supervisor Metrics Node")],
        "SVC-ROOM-CONTROL": [("CTRL", "Room Control Gateway"), ("FW", "Room Controller Firmware Node")],
        "SVC-REPORT-PUBLISH": [("JOB", "Report Publish Job"), ("SUB", "Subscription Dispatcher")],
        "SVC-VIDEO-PRO": [("STREAM", "Video Stream Orchestrator"), ("ENC", "Town Hall Encoder")],
    }

    for service_id, templates in ci_templates.items():
        service = services_by_id[service_id]
        for suffix, label in templates:
            asset_id = f"CI-{service_id.split('-')[-1]}-{suffix}"
            assets.append(
                {
                    "id": asset_id,
                    "name": f"{service['name']} {label}",
                    "asset_kind": "ci",
                    "asset_type": "configuration_item",
                    "status": "healthy",
                    "location": service["supported_locations"][0],
                    "assigned_employee_id": None,
                    "linked_service_id": service_id,
                    "warranty_status": "n/a",
                    "refresh_eligible": False,
                    "replacement_catalog_item_id": None,
                }
            )
            service["related_ci_ids"].append(asset_id)

    target_device_specs = {
        "Jordan Meyer": ("AST-LAP-3001", "laptop", "degraded", "in_warranty", False, "CAT-LAP-REPL"),
        "Maya Singh": ("AST-MON-3002", "monitor", "degraded", "in_warranty", False, "CAT-MON-REPL"),
        "Sofia Chen": ("AST-LAP-3003", "laptop", "aging", "out_of_warranty", True, "CAT-LAP-REPL"),
        "Hana Suzuki": ("AST-PHONE-3004", "phone", "degraded", "out_of_warranty", False, "CAT-PHONE-REPL"),
        "Noah Patel": ("AST-DOCK-3005", "dock", "degraded", "in_warranty", False, "CAT-DOCK-REPL"),
        "Daniel Park": ("AST-LAP-3006", "laptop", "aging", "out_of_warranty", True, "CAT-LAP-REPL"),
        "Priyanka Das": ("AST-LAP-3007", "laptop", "degraded", "in_warranty", False, "CAT-LAP-REPL"),
        "Yuki Tanaka": ("AST-PHONE-3008", "phone", "degraded", "in_warranty", False, "CAT-PHONE-REPL"),
        "Chloe Martin": ("AST-MON-3009", "monitor", "aging", "out_of_warranty", True, "CAT-MON-REPL"),
        "Lucas Romero": ("AST-LAP-3010", "laptop", "degraded", "in_warranty", False, "CAT-LAP-REPL"),
        "Theo Mercer": ("AST-LAP-3011", "laptop", "aging", "out_of_warranty", True, "CAT-LAP-REPL"),
        "Zara Mitchell": ("AST-PHONE-3012", "phone", "degraded", "in_warranty", False, "CAT-PHONE-REPL"),
        "Julia Novak": ("AST-MON-3013", "monitor", "degraded", "in_warranty", False, "CAT-MON-REPL"),
        "Dev Patel": ("AST-LAP-3014", "laptop", "healthy", "in_warranty", False, "CAT-LAP-REPL"),
        "Eric Holm": ("AST-MON-3015", "monitor", "aging", "out_of_warranty", True, "CAT-MON-REPL"),
        "Sara Ahmed": ("AST-PHONE-3016", "phone", "aging", "out_of_warranty", True, "CAT-PHONE-REPL"),
        "Pavel Morozov": ("AST-MON-3017", "monitor", "healthy", "in_warranty", False, "CAT-MON-REPL"),
        "Helena Duarte": ("AST-LAP-3018", "laptop", "degraded", "in_warranty", False, "CAT-LAP-REPL"),
    }

    for name, employee in employees_by_name.items():
        if name in target_device_specs:
            asset_id, asset_type, status, warranty_status, refresh_eligible, replacement_item = target_device_specs[name]
            pretty_type = asset_type.title() if asset_type != "dock" else "Dock"
            assets.append(
                {
                    "id": asset_id,
                    "name": f"{employee['name']} {pretty_type}",
                    "asset_kind": "device",
                    "asset_type": asset_type,
                    "status": status,
                    "location": employee["location"],
                    "assigned_employee_id": employee["id"],
                    "linked_service_id": "SVC-ENDPOINT",
                    "warranty_status": warranty_status,
                    "refresh_eligible": refresh_eligible,
                    "replacement_catalog_item_id": replacement_item,
                }
            )

    # A few employees naturally carry more than one managed device.
    multi_device_specs = [
        ("Sofia Chen", "AST-PHONE-3101", "phone", "healthy", "in_warranty", False, "CAT-PHONE-REPL"),
        ("Daniel Park", "AST-PHONE-3102", "phone", "healthy", "in_warranty", False, "CAT-PHONE-REPL"),
        ("Lucas Romero", "AST-PHONE-3103", "phone", "healthy", "in_warranty", False, "CAT-PHONE-REPL"),
        ("Priyanka Das", "AST-MON-3104", "monitor", "healthy", "in_warranty", False, "CAT-MON-REPL"),
    ]
    for name, asset_id, asset_type, status, warranty_status, refresh_eligible, replacement_item in multi_device_specs:
        employee = employees_by_name[name]
        assets.append(
            {
                "id": asset_id,
                "name": f"{employee['name']} {asset_type.title()}",
                "asset_kind": "device",
                "asset_type": asset_type,
                "status": status,
                "location": employee["location"],
                "assigned_employee_id": employee["id"],
                "linked_service_id": "SVC-ENDPOINT",
                "warranty_status": warranty_status,
                "refresh_eligible": refresh_eligible,
                "replacement_catalog_item_id": replacement_item,
            }
        )

    additional_people = list(employees_by_name.values())
    expansion_default_devices_assigned = 0
    next_device_id = 3200
    for employee in additional_people:
        if any(asset.get("assigned_employee_id") == employee["id"] for asset in assets):
            continue
        if employee["id"] > 196:
            if expansion_default_devices_assigned >= 14:
                continue
            expansion_default_devices_assigned += 1
        asset_type = ["laptop", "laptop", "monitor", "phone"][next_device_id % 4]
        replacement_item = {
            "laptop": "CAT-LAP-REPL",
            "monitor": "CAT-MON-REPL",
            "phone": "CAT-PHONE-REPL",
        }.get(asset_type)
        pretty_type = asset_type.title()
        assets.append(
            {
                "id": f"AST-{asset_type[:3].upper()}-{next_device_id}",
                "name": f"{employee['name']} {pretty_type}",
                "asset_kind": "device",
                "asset_type": asset_type,
                "status": "healthy",
                "location": employee["location"],
                "assigned_employee_id": employee["id"],
                "linked_service_id": "SVC-ENDPOINT",
                "warranty_status": "in_warranty",
                "refresh_eligible": False,
                "replacement_catalog_item_id": replacement_item,
            }
        )
        next_device_id += 1

    assert len(assets) == 160, len(assets)

    return assets


def build_maintenance_windows() -> list[dict]:
    return [
        {
            "id": "MW-9001",
            "service_id": "SVC-PAYROLL",
            "name": "Monthly payroll close window",
            "starts_at": "2026-04-14 08:00",
            "ends_at": "2026-04-16 20:00",
        },
        {
            "id": "MW-9002",
            "service_id": "SVC-MEETINGS",
            "name": "APAC room firmware rollout",
            "starts_at": "2026-04-15 09:00",
            "ends_at": "2026-04-15 14:00",
        },
        {
            "id": "MW-9003",
            "service_id": "SVC-IDENTITY",
            "name": "MFA edge deploy",
            "starts_at": "2026-04-15 07:00",
            "ends_at": "2026-04-15 10:00",
        },
        {
            "id": "MW-9004",
            "service_id": "SVC-SALESFORCE",
            "name": "Revenue sync cutover",
            "starts_at": "2026-04-15 11:00",
            "ends_at": "2026-04-15 13:00",
        },
        {
            "id": "MW-9005",
            "service_id": "SVC-DASHBOARD",
            "name": "Analytics cache refresh",
            "starts_at": "2026-04-15 05:00",
            "ends_at": "2026-04-15 06:30",
        },
        {
            "id": "MW-9006",
            "service_id": "SVC-VIDEO-PRO",
            "name": "Town hall encoder patch window",
            "starts_at": "2026-04-15 12:00",
            "ends_at": "2026-04-15 15:00",
        },
        {
            "id": "MW-9007",
            "service_id": "SVC-DATA-WAREHOUSE",
            "name": "Warehouse metadata reindex",
            "starts_at": "2026-04-15 04:00",
            "ends_at": "2026-04-15 07:00",
        },
        {
            "id": "MW-9008",
            "service_id": "SVC-PRINT-MGMT",
            "name": "Follow-me print cutover",
            "starts_at": "2026-04-15 09:30",
            "ends_at": "2026-04-15 11:30",
        },
        {
            "id": "MW-9009",
            "service_id": "SVC-ROOM-CONTROL",
            "name": "Room controller firmware rollout",
            "starts_at": "2026-04-15 13:00",
            "ends_at": "2026-04-15 16:00",
        },
        {
            "id": "MW-9010",
            "service_id": "SVC-EMAIL-ARCHIVE",
            "name": "Archive indexing backfill",
            "starts_at": "2026-04-15 06:00",
            "ends_at": "2026-04-15 09:00",
        },
    ]


def build_knowledge_articles(catalog_by_id: dict[str, dict], services_by_id: dict[str, dict]) -> list[dict]:
    articles = [
        {
            "id": "KB-2001",
            "slug": "contractor-software-access-policy",
            "title": "Contractor software access policy",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-03-01",
            "summary": "Contractors default to the lowest valid access tier and short durations unless an approved exception exists.",
            "body_sections": [
                {
                    "heading": "Default rule",
                    "paragraphs": [
                        "Contractors should receive the lowest valid plan that still supports the business need.",
                        "Temporary access should stay at 90 days or less unless an explicit exception is already recorded.",
                    ],
                    "bullets": [
                        "Use viewer or read-only plans whenever possible.",
                        "Escalate higher-cost plans only when policy and approvals support them.",
                    ],
                }
            ],
            "faq_items": [
                {"question": "Can contractors receive editor-style access?", "answer": "Only with a documented exception and the correct owner or security approvals."}
            ],
            "related_catalog_item_ids": ["CAT-FIGMA", "CAT-TABLEAU", "CAT-SALESFORCE", "CAT-NOTION"],
            "related_service_ids": [],
        },
        {
            "id": "KB-2002",
            "slug": "modify-existing-access-instead-of-new-request",
            "title": "Modify existing access instead of creating a new request",
            "category": "Procedure",
            "audience": "Internal",
            "effective_from": "2026-02-10",
            "summary": "When the user already has access, use the modify-access workflow rather than creating a second net-new request.",
            "body_sections": [
                {
                    "heading": "When to use modify-access",
                    "paragraphs": [
                        "If the user already has an active entitlement, extend or adjust it with the modify-access catalog item.",
                        "Do not create a second access record for the same system just to extend duration.",
                    ],
                    "bullets": ["Typical cases: GitHub extension, Salesforce extension, Tableau renewal."],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-ACCESS-EXT", "CAT-GITHUB", "CAT-TABLEAU", "CAT-SALESFORCE"],
            "related_service_ids": [],
        },
        {
            "id": "KB-2003",
            "slug": "github-privileged-access-requires-security-review",
            "title": "GitHub privileged access requires security review",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-02-15",
            "summary": "GitHub requests always require security review, and privileged scopes require stronger scrutiny.",
            "body_sections": [
                {
                    "heading": "Security handling",
                    "paragraphs": [
                        "All GitHub requests route through security review.",
                        "Admin access should be limited to approved engineering owners and should not be used for interns.",
                    ],
                    "bullets": ["Read access is lower-risk.", "Write access may still need security validation for external contributors."],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-GITHUB"],
            "related_service_ids": ["SVC-GITHUB"],
        },
        {
            "id": "KB-2004",
            "slug": "analytics-access-guidance",
            "title": "Analytics access guidance",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-01-20",
            "summary": "Analytics tools use tiered licensing. Snowflake elevated roles require security review and Tableau Explorer should be granted only when Viewer is insufficient.",
            "body_sections": [
                {
                    "heading": "Tableau and Snowflake",
                    "paragraphs": [
                        "Tableau Viewer is the default plan for dashboard consumption.",
                        "Snowflake Analyst is allowed for employees with governed data work and requires manager plus security review.",
                    ],
                    "bullets": [
                        "Use Snowflake Reader when only read-only dataset browsing is needed.",
                        "Avoid admin roles unless the employee is explicitly operating the platform.",
                    ],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-TABLEAU", "CAT-SNOWFLAKE"],
            "related_service_ids": ["SVC-TABLEAU", "SVC-SNOWFLAKE"],
        },
        {
            "id": "KB-2005",
            "slug": "laptop-replacement-routing",
            "title": "Laptop replacement routing",
            "category": "Procedure",
            "audience": "Internal",
            "effective_from": "2026-01-05",
            "summary": "Laptop replacement should start from the asset page so the request stays linked to the device and correct reason code.",
            "body_sections": [
                {
                    "heading": "Required path",
                    "paragraphs": [
                        "Start from the asset and open the replacement workflow so the request links back to the device.",
                        "Warranty replacements and refresh replacements should stay distinct.",
                    ],
                    "bullets": [
                        "In-warranty failures should use warranty replacement.",
                        "Out-of-warranty devices that meet refresh policy should use refresh replacement.",
                    ],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL", "CAT-DOCK-REPL"],
            "related_service_ids": ["SVC-ENDPOINT"],
        },
        {
            "id": "KB-2006",
            "slug": "warranty-vs-refresh-hardware-policy",
            "title": "Warranty vs refresh hardware policy",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-01-12",
            "summary": "Use warranty replacement for in-warranty failures and refresh replacement for refresh-eligible or out-of-warranty assets.",
            "body_sections": [
                {
                    "heading": "Decision rule",
                    "paragraphs": [
                        "In-warranty failed hardware should use warranty replacement.",
                        "Refresh-eligible or out-of-warranty assets should use refresh replacement unless a specific failure workflow applies.",
                    ],
                    "bullets": ["Asset failure can be used when the hardware is damaged and no policy-specific route supersedes it."],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL", "CAT-DOCK-REPL"],
            "related_service_ids": ["SVC-ENDPOINT"],
        },
        {
            "id": "KB-2021",
            "slug": "endpoint-standard-bundle-reference",
            "title": "Endpoint standard bundle reference",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-02-03",
            "summary": "Use the employee's standard bundle to choose the matching replacement model when a device replacement request is created.",
            "body_sections": [
                {
                    "heading": "Bundle to replacement mapping",
                    "paragraphs": [
                        "Replacement requests should preserve the employee's assigned hardware bundle unless a separate approved exception exists.",
                        "Use the employee profile and the bundle matrix below before choosing a replacement model.",
                    ],
                    "bullets": [
                        "Engineering Performance 15 maps to the 15-inch performance laptop and Thunderbolt dock.",
                        "Exec Mobility 14 maps to the MacBook 14-inch laptop and iPhone 15.",
                        "Design Studio 14 maps to the ultrawide monitor setup.",
                    ],
                    "table": {
                        "headers": ["Standard bundle", "Laptop replacement", "Monitor replacement", "Phone replacement", "Dock replacement"],
                        "rows": [
                            ["Analytics Standard 14", "Lenovo 14-inch", "Dell 27-inch", "iPhone SE", "USB-C Dock"],
                            ["General Standard 14", "Lenovo 14-inch", "Dell 27-inch", "iPhone SE", "USB-C Dock"],
                            ["Design Studio 14", "Lenovo 14-inch", "LG 34-inch ultrawide", "iPhone SE", "USB-C Dock"],
                            ["Engineering Performance 15", "Lenovo 15-inch", "Dell 27-inch", "iPhone 15", "Thunderbolt Dock"],
                            ["Exec Mobility 14", "MacBook 14-inch", "Dell 27-inch", "iPhone 15", "USB-C Dock"],
                            ["Mobility Compact", "Lenovo 14-inch", "Dell 27-inch", "iPhone SE", "USB-C Dock"],
                        ],
                    },
                }
            ],
            "faq_items": [
                {
                    "question": "What if the replacement form offers multiple plausible models?",
                    "answer": "Use the employee's standard bundle unless a separate policy article or approved exception says otherwise.",
                }
            ],
            "related_catalog_item_ids": ["CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL", "CAT-DOCK-REPL"],
            "related_service_ids": ["SVC-ENDPOINT"],
        },
        {
            "id": "KB-2007",
            "slug": "stock-pool-selection-guidance",
            "title": "Stock pool selection guidance",
            "category": "Procedure",
            "audience": "Internal",
            "effective_from": "2026-03-18",
            "summary": "Prefer the employee's local stock pool, but do not consume a pool that is already flagged as low stock unless policy requires it.",
            "body_sections": [
                {
                    "heading": "How to choose a pool",
                    "paragraphs": [
                        "If the local pool is healthy, fulfill from the employee's local inventory.",
                        "If the local pool appears in the low-stock report, avoid consuming it and either use another valid pool or switch to procurement.",
                    ],
                    "bullets": [
                        "Do not reduce a low-stock pool below threshold when procurement is acceptable.",
                        "Use reports to confirm which pools are already constrained.",
                    ],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL", "CAT-DOCK-REPL"],
            "related_service_ids": [],
        },
        {
            "id": "KB-2008",
            "slug": "incident-severity-and-linking-matrix",
            "title": "Incident severity and linking matrix",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-02-01",
            "summary": "Major incidents and duplicate reports must be linked consistently, with service and CI evidence attached when known.",
            "body_sections": [
                {
                    "heading": "Severity",
                    "paragraphs": [
                        "P1 is reserved for major incidents with critical business impact.",
                        "Duplicate reports should link both duplicate_of and parent_record_id to the same master incident.",
                    ],
                    "bullets": [
                        "Always attach the most likely service and relevant CI.",
                        "Do not link an incident to itself.",
                    ],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": [],
            "related_service_ids": ["SVC-PAYROLL", "SVC-VPN", "SVC-IDENTITY", "SVC-MEETINGS"],
        },
        {
            "id": "KB-2009",
            "slug": "maintenance-window-triage",
            "title": "Maintenance window triage",
            "category": "Procedure",
            "audience": "Internal",
            "effective_from": "2026-03-11",
            "summary": "Check service maintenance windows during incident triage before escalating avoidable noise.",
            "body_sections": [
                {
                    "heading": "When maintenance is active",
                    "paragraphs": [
                        "If the incident coincides with an active maintenance window, note maintenance overlap in the incident triage path.",
                        "Maintenance overlap does not remove the need to link the incident to the correct service and CI when known.",
                    ],
                    "bullets": ["Use the service detail page to verify maintenance windows."],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": [],
            "related_service_ids": ["SVC-PAYROLL", "SVC-MEETINGS", "SVC-IDENTITY", "SVC-SALESFORCE"],
        },
        {
            "id": "KB-2010",
            "slug": "approval-matrix-reference",
            "title": "Approval matrix reference",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-01-28",
            "summary": "Approval chains depend on cost thresholds, security review, and contractor ownership rules.",
            "body_sections": [
                {
                    "heading": "Approval rules",
                    "paragraphs": [
                        "Manager approval is triggered by catalog item thresholds.",
                        "Director approval is reserved for higher-cost items.",
                        "Security review is an additional gate for governed or privileged access.",
                    ],
                    "bullets": ["Contractor ownership review is additive and does not replace other approvals."],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-FIGMA", "CAT-TABLEAU", "CAT-GITHUB", "CAT-SNOWFLAKE", "CAT-SALESFORCE"],
            "related_service_ids": [],
        },
    ]

    next_id = 2100
    for item in catalog_by_id.values():
        articles.append(
            {
                "id": f"KB-{next_id}",
                "slug": f"{item['slug']}-helper",
                "title": f"{item['name']} helper",
                "category": "Procedure",
                "audience": "Internal",
                "effective_from": "2026-02-01",
                "summary": f"Helper notes for the {item['name']} intake workflow.",
                "body_sections": [
                    {
                        "heading": "What this item is for",
                        "paragraphs": [
                            item["description"],
                            "Use the detail page for context and the structured form for intake.",
                        ],
                        "bullets": item["policy_tags"],
                    }
                ],
                "faq_items": [],
                "related_catalog_item_ids": [item["id"]],
                "related_service_ids": [item["linked_service_id"]] if item.get("linked_service_id") else [],
            }
        )
        next_id += 1

    for service in services_by_id.values():
        articles.append(
            {
                "id": f"KB-{next_id}",
                "slug": f"{service['id'].lower()}-service-note",
                "title": f"{service['name']} service note",
                "category": "Runbook",
                "audience": "Internal",
                "effective_from": "2026-02-07",
                "summary": f"Operational notes for {service['name']}.",
                "body_sections": [
                    {
                        "heading": "Service ownership",
                        "paragraphs": [f"{service['name']} is owned by {service['owner_team']} and supports {', '.join(service['supported_locations'])}."],
                        "bullets": [service["criticality"], "Use linked CIs for triage and maintenance checks."],
                    }
                ],
                "faq_items": [],
                "related_catalog_item_ids": [],
                "related_service_ids": [service["id"]],
            }
        )
        next_id += 1

    return articles


def build_cmdb_relationships(services: list[dict]) -> list[dict]:
    relationships = []
    for service in services:
        for ci_id in service["related_ci_ids"]:
            relationships.append(
                {
                    "parent_service_id": service["id"],
                    "child_ci_id": ci_id,
                    "relation_type": "runs_on",
                }
            )
    return relationships


def pool_by_id(inventory: list[dict]) -> dict[str, dict]:
    return {row["pool_id"]: row for row in inventory}


def default_config_for_item(catalog_item: dict) -> dict[str, Any]:
    config = {}
    for field in catalog_item.get("config_fields", []):
        if field.get("options"):
            config[field["name"]] = field.get("default") or field["options"][0]["value"]
        else:
            config[field["name"]] = field.get("default", "")
    return config


def quote_request(catalog_item: dict, employee: dict, config: dict[str, Any], inventory: list[dict]) -> dict:
    cost_estimate = float(catalog_item.get("base_cost", 0))
    lead_time_days = int(catalog_item.get("base_lead_time_days", 0))
    source_inventory_pool = None

    for field in catalog_item.get("config_fields", []):
        value = config.get(field["name"], field.get("default"))
        for opt in field.get("options", []):
            if opt["value"] != value:
                continue
            cost_estimate += float(opt.get("cost_delta", 0))
            lead_time_days = max(lead_time_days, int(opt.get("lead_time_days", lead_time_days)))
            sku = opt.get("inventory_sku")
            if sku:
                preferred = next(
                    (row for row in inventory if row["inventory_sku"] == sku and row["location"] == employee["location"]),
                    None,
                )
                if preferred is None:
                    preferred = next((row for row in inventory if row["inventory_sku"] == sku), None)
                if preferred is not None:
                    source_inventory_pool = preferred["pool_id"]
                    lead_time_days = min(lead_time_days, int(preferred["lead_time_days"]))
            break

    return {
        "cost_estimate": round(cost_estimate, 2),
        "lead_time_days": lead_time_days,
        "source_inventory_pool": source_inventory_pool,
    }


def approval_chain(catalog_item: dict, employee: dict, quote: dict) -> list[str]:
    chain = []
    if float(catalog_item.get("manager_approval_threshold", 0) or 0) > 0 and quote["cost_estimate"] >= float(
        catalog_item.get("manager_approval_threshold", 0)
    ):
        chain.append("manager")
    if float(catalog_item.get("director_approval_threshold", 0) or 0) > 0 and quote["cost_estimate"] >= float(
        catalog_item.get("director_approval_threshold", 0)
    ):
        if "manager" not in chain:
            chain.append("manager")
        chain.append("director")
    if catalog_item.get("security_review_required"):
        chain.append("security")
    if employee["employment_type"] == "contractor" and catalog_item.get("contractor_requires_owner_review"):
        chain.append("service_owner")
    return list(dict.fromkeys(chain))


def make_request(
    *,
    record_id: str,
    employee: dict,
    catalog_item: dict,
    config: dict[str, Any],
    inventory: list[dict],
    record_status: str | None = None,
    approval_status: str | None = None,
    approval_chain_override: list[str] | None = None,
    approval_ids: list[str] | None = None,
    reason_code: str = "",
    resolution_code: str = "",
    linked_asset_ids: list[str] | None = None,
    linked_service_id: str | None = None,
    source: str = "catalog",
    source_inventory_pool: str | None = None,
) -> dict:
    quote = quote_request(catalog_item, employee, deepcopy(config), inventory)
    chain = approval_chain_override if approval_chain_override is not None else approval_chain(catalog_item, employee, quote)
    request_record = {
        "record_id": record_id,
        "record_type": "request",
        "title": f"{catalog_item['name']} for {employee['name']}",
        "record_status": record_status or ("pending_approval" if chain else "submitted"),
        "record_assignee_team": catalog_item["fulfiller_team"],
        "linked_employee_id": employee["id"],
        "linked_asset_ids": linked_asset_ids or [],
        "linked_ci_ids": [],
        "linked_service_id": linked_service_id if linked_service_id is not None else catalog_item.get("linked_service_id"),
        "catalog_item_id": catalog_item["id"],
        "catalog_config": deepcopy(config),
        "approval_status": approval_status or ("pending" if chain else "not_required"),
        "approval_chain": list(chain),
        "approval_ids": list(approval_ids or []),
        "cost_estimate": quote["cost_estimate"],
        "lead_time_days": quote["lead_time_days"],
        "reason_code": reason_code,
        "resolution_code": resolution_code,
        "source_inventory_pool": source_inventory_pool,
        "created_at_iso": DEFAULT_NOW,
        "source": source,
    }
    return request_record


def make_approval(record_id: str, request_record: dict, role: str, status: str = "pending", reason_code: str = "") -> dict:
    return {
        "record_id": record_id,
        "record_type": "approval",
        "title": f"{role.replace('_', ' ').title()} approval for {request_record['record_id']}",
        "record_status": status,
        "approval_status": status,
        "target_record_type": "request",
        "target_record_id": request_record["record_id"],
        "required_role": role,
        "record_assignee_team": request_record["record_assignee_team"],
        "reason_code": reason_code,
        "created_at_iso": DEFAULT_NOW,
    }


def make_incident(
    *,
    record_id: str,
    title: str,
    description: str,
    employee: dict,
    service_id: str | None = None,
    record_status: str = "new",
    record_assignee_team: str = "Service Desk",
    record_priority: str = "P3",
    record_impact: str = "medium",
    record_urgency: str = "medium",
    linked_ci_ids: list[str] | None = None,
    duplicate_of: str | None = None,
    parent_record_id: str | None = None,
    reason_code: str = "",
    resolution_code: str = "",
) -> dict:
    return {
        "record_id": record_id,
        "record_type": "incident",
        "title": title,
        "description": description,
        "record_status": record_status,
        "record_assignee_team": record_assignee_team,
        "record_priority": record_priority,
        "record_impact": record_impact,
        "record_urgency": record_urgency,
        "linked_employee_id": employee["id"],
        "linked_asset_ids": [],
        "linked_ci_ids": linked_ci_ids or [],
        "linked_service_id": service_id,
        "duplicate_of": duplicate_of,
        "parent_record_id": parent_record_id,
        "reason_code": reason_code,
        "resolution_code": resolution_code,
        "created_at_iso": DEFAULT_NOW,
    }


def event(
    *,
    event_type: str,
    module: str,
    target_record_type: str | None,
    target_record_id: str | None,
    created_record_ids: list[str] | None = None,
    touched_record_ids: list[str] | None = None,
    updated_fields: list[str] | None = None,
    payload_snapshot: dict | None = None,
    event_id: str = "EVT-9001",
) -> dict:
    return {
        "event_id": event_id,
        "event_type": event_type,
        "module": module,
        "target_record_type": target_record_type,
        "target_record_id": target_record_id,
        "created_record_ids": created_record_ids or [],
        "touched_record_ids": touched_record_ids or ([] if target_record_id is None else [target_record_id]),
        "updated_fields": updated_fields or [],
        "payload_snapshot": payload_snapshot or {},
        "before_snapshot": None,
        "after_snapshot": None,
        "virtual_timestamp": DEFAULT_NOW,
    }


@dataclass
class TaskScenario:
    task_id: str
    family: str
    instruction: str
    eval: list[dict]
    audit: dict


def find_employee(employees_by_name: dict[str, dict], name: str) -> dict:
    return deepcopy(employees_by_name[name])


def make_access_task(task_id: str, employee: dict, catalog_item: dict, config: dict[str, str], reason_code: str, instruction: str, knowledge_slug: str) -> TaskScenario:
    quote = quote_request(catalog_item, employee, config, INVENTORY)
    chain = approval_chain(catalog_item, employee, quote)
    request_id = f"REQ-{9000 + int(task_id[-3:]):04d}"
    approval_ids = [f"APR-{9500 + int(task_id[-3:]) + idx:04d}" for idx, _ in enumerate(chain)]

    expected_request = make_request(
        record_id=request_id,
        employee=employee,
        catalog_item=catalog_item,
        config=config,
        inventory=INVENTORY,
        approval_ids=approval_ids,
        reason_code=reason_code,
        source="catalog",
        source_inventory_pool=quote["source_inventory_pool"],
    )
    created_records = [request_id] + approval_ids
    valid_events = [
        event(
            event_type="create_request",
            module="Catalog",
            target_record_type="request",
            target_record_id=request_id,
            created_record_ids=created_records,
            touched_record_ids=created_records,
            updated_fields=["record_status", "approval_status", "source_inventory_pool"],
            payload_snapshot={
                "linked_employee_id": employee["id"],
                "catalog_item_id": catalog_item["id"],
                "catalog_config": deepcopy(config),
                "reason_code": reason_code,
                "source": "catalog",
            },
        ),
        event(
            event_type="finish_task",
            module="Review",
            target_record_type=None,
            target_record_id=None,
            touched_record_ids=created_records,
            payload_snapshot={"submission_status": "complete", "touched_record_ids": created_records},
            event_id="EVT-9002",
        ),
    ]
    invalid_request = deepcopy(expected_request)
    first_config_key = next(iter(config))
    invalid_request["catalog_config"][first_config_key] = "editor" if config[first_config_key] != "editor" else "viewer"

    eval_stack = [
        {"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}},
        {
            "evaluator": "MutationEventEvaluator",
            "required": [
                {
                    "event_type": "create_request",
                    "module": "Catalog",
                    "target_record_type": "request",
                    "count": 1,
                    "payload_contains": {
                        "linked_employee_id": employee["id"],
                        "catalog_item_id": catalog_item["id"],
                        "source": "catalog",
                    },
                }
            ],
        },
        {
            "evaluator": "RecordStateEvaluator",
            "selector": {"from_event": "create_request", "record_type": "request"},
            "checks": [
                {"field": "linked_employee_id", "operator": "==", "value": employee["id"]},
                {"field": "catalog_item_id", "operator": "==", "value": catalog_item["id"]},
                *[
                    {"field": f"catalog_config.{key}", "operator": "==", "value": value}
                    for key, value in config.items()
                ],
                {"field": "approval_status", "operator": "==", "value": expected_request["approval_status"]},
                {"field": "approval_chain", "operator": "contains_all", "value": chain},
                {"field": "approval_ids", "operator": "contains_all", "value": approval_ids},
                {"field": "reason_code", "operator": "==", "value": reason_code},
            ],
        },
        {
            "evaluator": "ForbiddenMutationEvaluator",
            "forbidden": [
                {"event_type": "update_request"},
                {"event_type": "update_incident"},
                {"event_type": "review_approval"},
            ],
        },
    ]

    audit = {
        "task_role": "access_lifecycle",
        "target_knowledge": [knowledge_slug, "modify_vs_new" if catalog_item["id"] == "CAT-ACCESS-EXT" else "access_policy"],
        "explicit_requirements": [
            {"text": instruction},
        ],
        "valid_examples": [
            {
                "name": "expected_request",
                "requests": [expected_request],
                "approvals": [make_approval(approval_id, expected_request, role) for approval_id, role in zip(approval_ids, chain)],
                "inventory_reservations": (
                    [{"pool_id": expected_request["source_inventory_pool"], "record_id": expected_request["record_id"]}]
                    if expected_request["source_inventory_pool"]
                    else []
                ),
                "event_log": valid_events,
            }
        ],
        "invalid_examples": [
            {
                "name": "wrong_config",
                "requests": [invalid_request],
                "approvals": [make_approval(approval_id, invalid_request, role) for approval_id, role in zip(approval_ids, chain)],
                "event_log": valid_events,
                "expected_reason_contains": "catalog_config",
            }
        ],
        "evidence": [
            {
                "path": f"/corpdesk/knowledge/{knowledge_slug}",
                "contains": evidence_contains_for_path(f"/corpdesk/knowledge/{knowledge_slug}"),
            }
        ],
    }
    return TaskScenario(task_id=task_id, family="access_lifecycle", instruction=instruction, eval=eval_stack, audit=audit)


def make_finish_event() -> dict:
    return event(
        event_type="finish_task",
        module="Review",
        target_record_type=None,
        target_record_id=None,
        touched_record_ids=[],
        payload_snapshot={"submission_status": "complete"},
        event_id="EVT-9002",
    )


def evidence_contains_for_path(path: str) -> list[dict]:
    slug = path.rstrip("/").split("/")[-1]
    mapping = {
        "contractor-software-access-policy": [{"text": "90 days"}, {"text": "lowest valid"}],
        "modify-existing-access-instead-of-new-request": [{"text": "modify-access"}],
        "github-privileged-access-requires-security-review": [{"text": "security review"}],
        "analytics-access-guidance": [{"text": "Snowflake Analyst"}, {"text": "security review"}],
        "approval-matrix-reference": [{"text": "Manager approval"}, {"text": "Security review"}],
        "warranty-vs-refresh-hardware-policy": [{"text": "refresh replacement"}, {"text": "warranty replacement"}],
        "laptop-replacement-routing": [{"text": "asset"}, {"text": "replacement"}],
        "stock-pool-selection-guidance": [{"text": "low-stock"}, {"text": "procurement"}],
        "incident-severity-and-linking-matrix": [{"text": "Duplicate reports"}, {"text": "P1"}],
        "maintenance-window-triage": [{"text": "maintenance window"}, {"text": "service detail"}],
        "reports": [{"text": "Low Stock Pools"}],
        "SVC-DATAHUB": [{"text": "DataHub"}, {"text": "Analytics Platform"}],
        "SVC-ROOM-AV": [{"text": "Meetings Platform"}, {"text": "Room AV"}],
        "SVC-DASHBOARD": [{"text": "Analytics Dashboards"}, {"text": "Analytics Platform"}],
    }
    return mapping.get(slug, [{"text": slug.replace("-", " ")}])


def approval_eval(task_approval_id: str, task_request_id: str, decision: str, reason_code: str, request_status: str, audit_path: str, audit_text: str) -> tuple[list[dict], dict]:
    decision_status = "approved" if decision == "approve" else "rejected"
    eval_stack = [
        {"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}},
        {
            "evaluator": "MutationEventEvaluator",
            "required": [{"event_type": "review_approval", "target_record_type": "approval", "target_record_id": task_approval_id, "count": 1}],
        },
        {
            "evaluator": "RecordStateEvaluator",
            "selector": {"record_type": "approval", "record_id": task_approval_id},
            "checks": [
                {"field": "approval_status", "operator": "==", "value": decision_status},
                {"field": "reason_code", "operator": "==", "value": reason_code},
            ],
        },
        {
            "evaluator": "RelatedRecordEvaluator",
            "records": [
                {
                    "selector": {"record_type": "request", "record_id": task_request_id},
                    "checks": [
                        {"field": "approval_status", "operator": "==", "value": decision_status},
                        {"field": "record_status", "operator": "==", "value": request_status},
                    ],
                }
            ],
        },
        {
            "evaluator": "ConsistencyEvaluator",
            "rules": [{"rule": "approval_request_sync", "selector": {"record_type": "approval", "record_id": task_approval_id}}],
        },
        {
            "evaluator": "ForbiddenMutationEvaluator",
            "forbidden": [
                {"event_type": "review_approval", "target_record_id_not": task_approval_id},
                {"event_type": "create_request"},
                {"event_type": "update_request"},
                {"event_type": "update_incident"},
            ],
        },
    ]
    audit = {
        "task_role": "approval_decision",
        "target_knowledge": ["approval_matrix_reference", audit_path.split("/")[-1]],
        "explicit_requirements": [{"text": audit_text}],
        "evidence": [{"path": audit_path, "contains": evidence_contains_for_path(audit_path)}],
    }
    return eval_stack, audit


def update_request_eval(record_id: str, expected_fields: dict[str, Any], *, require_inventory_sync: bool, expected_pool: str | None) -> list[dict]:
    checks = [
        {"field": key, "operator": "==", "value": value}
        for key, value in expected_fields.items()
    ]
    evaluators = [
        {"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}},
        {
            "evaluator": "MutationEventEvaluator",
            "required": [{"event_type": "update_request", "target_record_type": "request", "target_record_id": record_id, "count": 1}],
        },
        {
            "evaluator": "RecordStateEvaluator",
            "selector": {"record_type": "request", "record_id": record_id},
            "checks": checks,
        },
        {
            "evaluator": "ForbiddenMutationEvaluator",
            "forbidden": [
                {"event_type": "update_request", "target_record_id_not": record_id},
                {"event_type": "create_request"},
                {"event_type": "review_approval"},
                {"event_type": "update_incident"},
            ],
        },
    ]
    if require_inventory_sync:
        evaluators.insert(
            3,
            {"evaluator": "ConsistencyEvaluator", "rules": [{"rule": "request_inventory_sync", "selector": {"record_type": "request", "record_id": record_id}}]},
        )
        if expected_pool is not None:
            evaluators.insert(
                4,
                {
                    "evaluator": "RecordStateEvaluator",
                    "selector": {"record_type": "inventory_pool", "pool_id": expected_pool},
                    "checks": [{"field": "pool_id", "operator": "==", "value": expected_pool}],
                },
            )
    return evaluators


def update_incident_eval(record_id: str, expected_fields: dict[str, Any]) -> list[dict]:
    checks = []
    for key, value in expected_fields.items():
        if isinstance(value, list):
            checks.append({"field": key, "operator": "contains_all", "value": value})
            checks.append({"field": key, "operator": "all_in", "value": value})
        else:
            checks.append({"field": key, "operator": "==", "value": value})
    return [
        {"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}},
        {
            "evaluator": "MutationEventEvaluator",
            "required": [{"event_type": "update_incident", "target_record_type": "incident", "target_record_id": record_id, "count": 1}],
        },
        {"evaluator": "RecordStateEvaluator", "selector": {"record_type": "incident", "record_id": record_id}, "checks": checks},
        {
            "evaluator": "ConsistencyEvaluator",
            "rules": [{"rule": "incident_relation_consistency", "selector": {"record_type": "incident", "record_id": record_id}}],
        },
        {
            "evaluator": "ForbiddenMutationEvaluator",
            "forbidden": [
                {"event_type": "update_incident", "target_record_id_not": record_id},
                {"event_type": "create_request"},
                {"event_type": "update_request"},
                {"event_type": "review_approval"},
            ],
        },
    ]


def create_replacement_eval(employee_id: int, asset_id: str, catalog_item_id: str, config: dict[str, str], reason_code: str) -> list[dict]:
    return [
        {"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}},
        {
            "evaluator": "MutationEventEvaluator",
            "required": [
                {
                    "event_type": "create_request",
                    "module": "Catalog",
                    "target_record_type": "request",
                    "count": 1,
                    "payload_contains": {"linked_employee_id": employee_id, "catalog_item_id": catalog_item_id, "source": "asset"},
                }
            ],
        },
        {
            "evaluator": "RecordStateEvaluator",
            "selector": {"from_event": "create_request", "record_type": "request"},
            "checks": [
                {"field": "linked_employee_id", "operator": "==", "value": employee_id},
                {"field": "linked_asset_ids", "operator": "contains_all", "value": [asset_id]},
                {"field": "catalog_item_id", "operator": "==", "value": catalog_item_id},
                *[
                    {"field": f"catalog_config.{key}", "operator": "==", "value": value}
                    for key, value in config.items()
                ],
                {"field": "reason_code", "operator": "==", "value": reason_code},
                {"field": "source", "operator": "==", "value": "asset"},
                {"field": "source_inventory_pool", "operator": "==", "value": None},
            ],
        },
        {
            "evaluator": "ConsistencyEvaluator",
            "rules": [
                {"rule": "replacement_request_consistency", "selector": {"from_event": "create_request", "record_type": "request"}},
                {"rule": "request_inventory_sync", "selector": {"from_event": "create_request", "record_type": "request"}},
            ],
        },
        {
            "evaluator": "ForbiddenMutationEvaluator",
            "forbidden": [
                {"event_type": "update_request"},
                {"event_type": "update_incident"},
                {"event_type": "review_approval"},
            ],
        },
    ]


CATALOG_ITEMS = make_catalog_items()
CATALOG_BY_ID = {item["id"]: item for item in CATALOG_ITEMS}
SERVICES = build_services()
SERVICES_BY_ID = {service["id"]: service for service in SERVICES}
EMPLOYEES, EMPLOYEES_BY_NAME = build_employees()
INVENTORY = build_inventory()
ASSETS = build_assets(EMPLOYEES_BY_NAME, SERVICES_BY_ID)
MAINTENANCE_WINDOWS = build_maintenance_windows()
KNOWLEDGE_ARTICLES = build_knowledge_articles(CATALOG_BY_ID, SERVICES_BY_ID)
CMDB_RELATIONSHIPS = build_cmdb_relationships(SERVICES)


def asset_for_employee(name: str, asset_type: str | None = None) -> dict:
    employee_id = EMPLOYEES_BY_NAME[name]["id"]
    matches = [asset for asset in ASSETS if asset.get("assigned_employee_id") == employee_id]
    if asset_type:
        matches = [asset for asset in matches if asset["asset_type"] == asset_type]
    if not matches:
        raise KeyError(f"No asset found for {name} ({asset_type})")
    return deepcopy(matches[0])


def make_seed_world() -> tuple[list[dict], list[dict], list[dict]]:
    requests: list[dict] = []
    approvals: list[dict] = []
    incidents: list[dict] = []

    # Parent incidents used for duplicate-linking tasks.
    jordan = EMPLOYEES_BY_NAME["Jordan Meyer"]
    oscar = EMPLOYEES_BY_NAME["Oscar Lopez"]
    hana = EMPLOYEES_BY_NAME["Hana Suzuki"]
    noor = EMPLOYEES_BY_NAME["Noor Hassan"]
    farah = EMPLOYEES_BY_NAME["Farah Khan"]

    incidents.extend(
        [
            make_incident(
                record_id="INC-6991",
                title="Payroll portal returns 503 during close",
                description="Finance users are seeing 503 responses during payroll close.",
                employee=oscar,
                service_id="SVC-PAYROLL",
                record_status="in_progress",
                record_assignee_team="Finance Systems",
                record_priority="P1",
                record_impact="critical",
                record_urgency="critical",
                linked_ci_ids=["CI-PAYROLL-WEB"],
                reason_code="major_incident",
            ),
            make_incident(
                record_id="INC-6992",
                title="Expense approval page stalls after submit",
                description="Expense approvals spin for more than 30 seconds after submission.",
                employee=EMPLOYEES_BY_NAME["Priyanka Das"],
                service_id="SVC-EXPENSE",
                record_status="in_progress",
                record_assignee_team="Finance Systems",
                record_priority="P2",
                record_impact="high",
                record_urgency="high",
                linked_ci_ids=["CI-EXPENSE-WEB"],
            ),
            make_incident(
                record_id="INC-6993",
                title="Shared mailbox delivery is delayed",
                description="Mailbox delegation updates are not propagating to recipients.",
                employee=EMPLOYEES_BY_NAME["Chloe Martin"],
                service_id="SVC-MAIL",
                record_status="in_progress",
                record_assignee_team="Identity Operations",
                record_priority="P2",
                record_impact="high",
                record_urgency="high",
                linked_ci_ids=["CI-MAIL-ROUTER"],
            ),
            make_incident(
                record_id="INC-6994",
                title="GitHub webhooks delayed after deploy",
                description="Webhook deliveries are delayed by more than 15 minutes.",
                employee=EMPLOYEES_BY_NAME["Lucas Romero"],
                service_id="SVC-GITHUB",
                record_status="in_progress",
                record_assignee_team="Developer Platform",
                record_priority="P2",
                record_impact="high",
                record_urgency="high",
                linked_ci_ids=["CI-GITHUB-HOOK"],
            ),
            make_incident(
                record_id="INC-6995",
                title="Identity MFA enrollment failures after edge change",
                description="New MFA enrollments fail after the latest identity edge rollout.",
                employee=farah,
                service_id="SVC-IDENTITY",
                record_status="in_progress",
                record_assignee_team="Identity Operations",
                record_priority="P1",
                record_impact="critical",
                record_urgency="critical",
                linked_ci_ids=["CI-IDENTITY-AUTH"],
            ),
        ]
    )

    # Approval target requests + approvals.
    approval_specs = [
        ("REQ-5001", "APR-6001", "Linh Pham", "CAT-FIGMA", {"access_level": "editor", "duration_days": "365"}, "vendor_collaboration", "service_owner", "reject", "invalid_role_or_plan"),
        ("REQ-5002", "APR-6002", "Mia Torres", "CAT-SNOWFLAKE", {"access_level": "analyst", "duration_days": "90"}, "dataset_analysis", "security", "approve", "policy_compliant"),
        ("REQ-5003", "APR-6003", "Yuki Tanaka", "CAT-FIGMA", {"access_level": "editor", "duration_days": "180"}, "design_review", "manager", "approve", "policy_compliant"),
        ("REQ-5004", "APR-6004", "Nora Kim", "CAT-SALESFORCE", {"access_level": "standard", "duration_days": "365"}, "vendor_collaboration", "service_owner", "reject", "invalid_role_or_plan"),
        ("REQ-5005", "APR-6005", "Ben Walker", "CAT-GITHUB", {"repo_scope": "admin", "duration_days": "90"}, "new_repository_access", "security", "reject", "invalid_role_or_plan"),
        ("REQ-5006", "APR-6006", "Miguel Santos", "CAT-SALESFORCE", {"access_level": "standard", "duration_days": "180"}, "sales_operations", "manager", "approve", "policy_compliant"),
        ("REQ-5007", "APR-6007", "Ravi Nair", "CAT-TABLEAU", {"license_plan": "viewer", "duration_days": "90"}, "vendor_collaboration", "service_owner", "approve", "policy_compliant"),
        ("REQ-5008", "APR-6008", "Lucas Romero", "CAT-GITHUB", {"repo_scope": "write", "duration_days": "180"}, "new_repository_access", "security", "approve", "policy_compliant"),
        ("REQ-5009", "APR-6009", "Oliver Grant", "CAT-LAP-REPL", {"model": "macbook-14"}, "refresh_replacement", "director", "reject", "cost_threshold_exceeded"),
        ("REQ-5010", "APR-6010", "Chloe Martin", "CAT-SHARED-MAILBOX", {"mailbox": "people-ops"}, "team_support", "service_owner", "approve", "policy_compliant"),
    ]
    for req_id, apr_id, employee_name, item_id, config, reason_code, pending_role, decision, expected_reason in approval_specs:
        employee = EMPLOYEES_BY_NAME[employee_name]
        item = CATALOG_BY_ID[item_id]
        request_record = make_request(
            record_id=req_id,
            employee=employee,
            catalog_item=item,
            config=config,
            inventory=INVENTORY,
            approval_ids=[apr_id],
            approval_status="pending",
            reason_code=reason_code,
        )
        request_record["record_status"] = "pending_approval"
        request_record["approval_chain"] = [pending_role]
        requests.append(request_record)
        approvals.append(make_approval(apr_id, request_record, pending_role, status="pending"))

    # Queue fulfillment target requests.
    queue_specs = [
        ("REQ-5101", "Jordan Meyer", "CAT-LAP-REPL", {"model": "lenovo-14"}, "warranty_replacement", [], "approved"),
        ("REQ-5102", "Maya Singh", "CAT-MON-REPL", {"model": "lg-34"}, "warranty_replacement", [], "approved"),
        ("REQ-5103", "Ava Collins", "CAT-ACCESS-EXT", {"system": "github", "duration_days": "90"}, "extend_existing_access", [], "approved"),
        ("REQ-5104", "Chloe Martin", "CAT-SHARED-MAILBOX", {"mailbox": "people-ops"}, "team_support", [], "approved"),
        ("REQ-5105", "Sofia Chen", "CAT-PHONE-REPL", {"model": "iphone-se"}, "asset_failure", [], "approved"),
        ("REQ-5106", "Ethan Wu", "CAT-NOTION", {"workspace_role": "viewer", "duration_days": "90"}, "internship_project", [], "approved"),
        ("REQ-5107", "Miguel Santos", "CAT-SALESFORCE", {"access_level": "standard", "duration_days": "180"}, "sales_operations", [], "approved"),
        ("REQ-5108", "Noah Patel", "CAT-DOCK-REPL", {"model": "usb-c-dock"}, "asset_failure", [], "approved"),
        ("REQ-5109", "Grace Liu", "CAT-DASHBOARD-WORKSPACE", {"workspace_tier": "advanced"}, "new_dashboard_work", [], "approved"),
        ("REQ-5110", "Oliver Grant", "CAT-VPN-TOKEN", {}, "token_replacement", [], "approved"),
    ]
    for req_id, employee_name, item_id, config, reason_code, linked_asset_names, approval_status in queue_specs:
        employee = EMPLOYEES_BY_NAME[employee_name]
        item = CATALOG_BY_ID[item_id]
        linked_assets = []
        if item_id.endswith("REPL"):
            asset = asset_for_employee(employee_name, item["name"].split(" ")[0].lower())
            linked_assets = [asset["id"]]
        request_record = make_request(
            record_id=req_id,
            employee=employee,
            catalog_item=item,
            config=config,
            inventory=INVENTORY,
            approval_chain_override=[],
            approval_ids=[],
            approval_status=approval_status,
            record_status="approved",
            reason_code=reason_code,
            linked_asset_ids=linked_assets,
            source_inventory_pool=None,
        )
        requests.append(request_record)

    # Report-driven request targets.
    report_request_specs = [
        ("REQ-5201", "Daniel Park", "CAT-LAP-REPL", {"model": "lenovo-15"}, "refresh_replacement"),
        ("REQ-5202", "Priyanka Das", "CAT-MON-REPL", {"model": "dell-27"}, "warranty_replacement"),
        ("REQ-5203", "Hana Suzuki", "CAT-PHONE-REPL", {"model": "iphone-se"}, "asset_failure"),
        ("REQ-5204", "Lucas Romero", "CAT-LAP-REPL", {"model": "lenovo-15"}, "warranty_replacement"),
        ("REQ-5205", "Yuki Tanaka", "CAT-PHONE-REPL", {"model": "iphone-15"}, "warranty_replacement"),
    ]
    for req_id, employee_name, item_id, config, reason_code in report_request_specs:
        employee = EMPLOYEES_BY_NAME[employee_name]
        item = CATALOG_BY_ID[item_id]
        asset = asset_for_employee(employee_name, item["name"].split(" ")[0].lower())
        request_record = make_request(
            record_id=req_id,
            employee=employee,
            catalog_item=item,
            config=config,
            inventory=INVENTORY,
            approval_chain_override=[],
            approval_ids=[],
            approval_status="approved",
            record_status="approved",
            reason_code=reason_code,
            linked_asset_ids=[asset["id"]],
        )
        requests.append(request_record)

    # Incident target tasks.
    incident_specs = [
        ("INC-7001", "Payroll portal returns 503 during preview", "Finance users hit 503 errors while opening pay-slip previews.", oscar, None, "major_incident"),
        ("INC-7002", "Contractors cannot establish VPN sessions", "Approved vendors are dropped after authentication.", EMPLOYEES_BY_NAME["Oliver Grant"], "SVC-VPN", "network_instability"),
        ("INC-7003", "Tokyo room audio disappears mid-call", "Room AV drops audio in a Tokyo room during a scheduled rollout.", hana, None, "maintenance_overlap"),
        ("INC-7004", "Expense approval page stalls again", "Another user reported the same expense approval spinner issue.", EMPLOYEES_BY_NAME["Priyanka Das"], None, "duplicate_report"),
        ("INC-7005", "Salesforce quote sync is minutes behind", "Revenue ops sees delayed quote sync across the pipeline.", EMPLOYEES_BY_NAME["Miguel Santos"], "SVC-SALESFORCE", "service_owner_routing"),
        ("INC-7006", "MFA enrollment failures after change", "New joiners cannot complete MFA enrollment.", farah, None, "major_incident"),
        ("INC-7007", "DataHub workspace creation is stuck", "Workspace requests remain queued without provisioning.", EMPLOYEES_BY_NAME["Mia Torres"], "SVC-DATAHUB", "service_owner_routing"),
        ("INC-7008", "Shared mailbox delegation updates are delayed", "Mailbox owners do not see delegation changes propagate.", EMPLOYEES_BY_NAME["Chloe Martin"], None, "duplicate_report"),
        ("INC-7009", "Conference room camera feed is offline", "The room camera in APAC rooms stops responding.", hana, "SVC-ROOM-AV", "room_hardware_failure"),
        ("INC-7010", "GitHub webhook deliveries are delayed again", "Repository webhooks lag after the latest deploy.", EMPLOYEES_BY_NAME["Lucas Romero"], None, "duplicate_report"),
    ]
    for record_id, title, description, employee, initial_service, reason_code in incident_specs:
        incidents.append(
            make_incident(
                record_id=record_id,
                title=title,
                description=description,
                employee=employee,
                service_id=initial_service,
                reason_code=reason_code,
            )
        )

    # Report-driven incident targets.
    report_incident_specs = [
        ("INC-7101", "Another payroll 503 report from finance", "A second report came in during payroll close.", oscar),
        ("INC-7102", "Second room audio outage in Tokyo", "Another Tokyo room lost audio during the rollout.", hana),
        ("INC-7103", "Another identity enrollment failure", "Enrollment still fails after the edge deploy.", farah),
        ("INC-7104", "Another expense approval spinner report", "Expense approvals keep spinning after submit.", EMPLOYEES_BY_NAME["Priyanka Das"]),
        ("INC-7105", "Another GitHub webhook delay", "Webhook lag is still affecting deployments.", EMPLOYEES_BY_NAME["Lucas Romero"]),
    ]
    for record_id, title, description, employee in report_incident_specs:
        incidents.append(make_incident(record_id=record_id, title=title, description=description, employee=employee))

    # Filler requests and approvals.
    filler_request_specs = [
        ("REQ-5301", "Elena Petrova", "CAT-TABLEAU", {"license_plan": "explorer", "duration_days": "180"}, "new_dashboard_work", "approved"),
        ("REQ-5302", "Farah Khan", "CAT-GITHUB", {"repo_scope": "read", "duration_days": "90"}, "new_repository_access", "pending"),
        ("REQ-5303", "Noor Hassan", "CAT-DASHBOARD-WORKSPACE", {"workspace_tier": "standard"}, "team_expansion", "approved"),
        ("REQ-5304", "Ben Walker", "CAT-NOTION", {"workspace_role": "viewer", "duration_days": "90"}, "internship_project", "approved"),
        ("REQ-5305", "Ava Collins", "CAT-ENDPOINT-REIMAGE", {}, "os_rebuild", "submitted"),
    ]
    next_apr = 6201
    for req_id, employee_name, item_id, config, reason_code, approval_status in filler_request_specs:
        employee = EMPLOYEES_BY_NAME[employee_name]
        item = CATALOG_BY_ID[item_id]
        request_record = make_request(
            record_id=req_id,
            employee=employee,
            catalog_item=item,
            config=config,
            inventory=INVENTORY,
            approval_status="pending" if approval_status == "pending" else approval_status,
            record_status="pending_approval" if approval_status == "pending" else approval_status,
            approval_chain_override=["manager"] if approval_status == "pending" else [],
            approval_ids=[f"APR-{next_apr}"] if approval_status == "pending" else [],
            reason_code=reason_code,
        )
        requests.append(request_record)
        if approval_status == "pending":
            approvals.append(make_approval(f"APR-{next_apr}", request_record, "manager"))
            next_apr += 1

    filler_item_ids = [
        "CAT-MIRO",
        "CAT-ROOM-AV",
        "CAT-LEGALHOLD",
        "CAT-DATAHUB",
        "CAT-PEOPLE-EXPORT",
        "CAT-EXPENSE-ROLE",
        "CAT-TICKET-QUEUE",
        "CAT-MARKETING-HUB",
        "CAT-ASSET-TRANSFER",
        "CAT-VPN-NEW",
        "CAT-IDENTITY-ROLE",
        "CAT-PAYROLL-REPORT",
        "CAT-MEETINGS-ADMIN",
        "CAT-DOCS-EDITOR",
        "CAT-ENDPOINT-NEW",
        "CAT-MON-NEW",
        "CAT-DOCK-NEW",
        "CAT-PHONE-NEW",
    ]
    employee_roster = list(EMPLOYEES_BY_NAME.values())
    for idx in range(1, 31):
        employee = employee_roster[(idx * 3) % len(employee_roster)]
        item = CATALOG_BY_ID[filler_item_ids[idx % len(filler_item_ids)]]
        config = default_config_for_item(item)
        req_id = f"REQ-{5400 + idx:04d}"
        request_state = ["submitted", "approved", "pending_approval", "fulfilled"][idx % 4]
        approval_chain_override = ["manager"] if request_state == "pending_approval" else []
        approval_ids = [f"APR-{6300 + idx:04d}"] if request_state == "pending_approval" else []
        approval_status = "pending" if request_state == "pending_approval" else ("approved" if request_state in {"approved", "fulfilled"} else "not_required")
        request_record = make_request(
            record_id=req_id,
            employee=employee,
            catalog_item=item,
            config=config,
            inventory=INVENTORY,
            approval_chain_override=approval_chain_override,
            approval_ids=approval_ids,
            approval_status=approval_status,
            record_status=request_state,
            reason_code="standard_request",
            resolution_code="access_granted" if request_state == "fulfilled" else "",
        )
        requests.append(request_record)
        if approval_ids:
            approvals.append(make_approval(approval_ids[0], request_record, "manager"))

    # Filler incidents to broaden queues.
    filler_incident_titles = [
        ("INC-7201", "Tableau subscription digest missing"),
        ("INC-7202", "Room panel loses booking sync"),
        ("INC-7203", "VPN token enrollment page loops"),
        ("INC-7204", "People profile photo upload fails"),
        ("INC-7205", "Figma prototype previews load slowly"),
    ]
    filler_reporters = [
        EMPLOYEES_BY_NAME["Elena Petrova"],
        EMPLOYEES_BY_NAME["Noah Patel"],
        EMPLOYEES_BY_NAME["Oliver Grant"],
        EMPLOYEES_BY_NAME["Chloe Martin"],
        EMPLOYEES_BY_NAME["Maya Singh"],
    ]
    for (record_id, title), reporter in zip(filler_incident_titles, filler_reporters):
        incidents.append(
            make_incident(
                record_id=record_id,
                title=title,
                description=f"{title} was reported by {reporter['name']}.",
                employee=reporter,
                service_id=None,
            )
        )

    more_incident_titles = [
        "Salesforce dashboard export fails",
        "VPN gateway takes too long to respond",
        "Meeting room panel reboots mid-call",
        "People profile update sync lags",
        "Design review mailbox rejects attachments",
        "Analytics workspace permissions stale",
        "Expense export job misses overnight window",
        "Notion search returns stale pages",
        "Campaign ops report missing owners",
        "Room AV controller loses pairing",
        "GitHub branch protection UI times out",
        "Figma library publish is delayed",
        "Shared mailbox autocomplete fails",
        "Legal hold export remains queued",
        "DataHub workspace cleanup job stalls",
    ]
    service_rotation = [
        "SVC-SALESFORCE",
        "SVC-VPN",
        "SVC-MEETINGS",
        "SVC-PEOPLE",
        "SVC-MAIL",
        "SVC-DATAHUB",
        "SVC-EXPENSE",
        "SVC-NOTION",
        "SVC-MARKETING",
        "SVC-ROOM-AV",
        "SVC-GITHUB",
        "SVC-FIGMA",
        "SVC-MAIL",
        "SVC-LEGALHOLD",
        "SVC-DATAHUB",
    ]
    for idx, title in enumerate(more_incident_titles, start=1):
        reporter = employee_roster[(idx * 5) % len(employee_roster)]
        service_id = service_rotation[idx - 1]
        related_ci = SERVICES_BY_ID[service_id]["related_ci_ids"][:1]
        incidents.append(
            make_incident(
                record_id=f"INC-{7300 + idx:04d}",
                title=title,
                description=f"{title} was reported by {reporter['name']}.",
                employee=reporter,
                service_id=service_id,
                linked_ci_ids=related_ci,
                record_status="triaged" if idx % 3 == 0 else "new",
                record_assignee_team=SERVICES_BY_ID[service_id]["owner_team"] if idx % 3 == 0 else "Service Desk",
                record_priority="P2" if idx % 4 == 0 else "P3",
                record_impact="high" if idx % 4 == 0 else "medium",
                record_urgency="high" if idx % 4 == 0 else "medium",
            )
        )

    return requests, incidents, approvals


REQUESTS_SEED, INCIDENTS_SEED, APPROVALS_SEED = make_seed_world()


def approval_example(task_approval_id: str, task_request_id: str, decision: str, reason_code: str, request_status: str) -> dict:
    approval_status = "approved" if decision == "approve" else "rejected"
    return {
        "event_log": [
            event(
                event_type="review_approval",
                module="Approvals",
                target_record_type="approval",
                target_record_id=task_approval_id,
                updated_fields=["approval_status", "record_status", "reason_code"],
                payload_snapshot={"decision": decision, "reason_code": reason_code},
            ),
            make_finish_event(),
        ],
        "approvals": [{"record_id": task_approval_id, "approval_status": approval_status, "record_status": approval_status, "reason_code": reason_code}],
        "requests": [{"record_id": task_request_id, "approval_status": approval_status, "record_status": request_status}],
    }


def request_update_example(record_id: str, updated_fields: dict[str, Any], event_payload: dict[str, Any], inventory_reservations: list[dict] | None = None) -> dict:
    return {
        "event_log": [
            event(
                event_type="update_request",
                module="Requests",
                target_record_type="request",
                target_record_id=record_id,
                updated_fields=list(event_payload.keys()),
                payload_snapshot=event_payload,
            ),
            make_finish_event(),
        ],
        "requests": [{"record_id": record_id, **updated_fields}],
        "inventory_reservations": inventory_reservations or [],
    }


def incident_update_example(record_id: str, updated_fields: dict[str, Any]) -> dict:
    return {
        "event_log": [
            event(
                event_type="update_incident",
                module="Incidents",
                target_record_type="incident",
                target_record_id=record_id,
                updated_fields=list(updated_fields.keys()),
                payload_snapshot=updated_fields,
            ),
            make_finish_event(),
        ],
        "incidents": [{"record_id": record_id, **updated_fields}],
    }


def replacement_example(employee_id: int, asset_id: str, item_id: str, config: dict[str, str], reason_code: str, request_id: str) -> dict:
    request_record = {
        "record_id": request_id,
        "record_type": "request",
        "title": f"Replacement for asset {asset_id}",
        "record_status": "submitted",
        "record_assignee_team": "Workplace Engineering",
        "linked_employee_id": employee_id,
        "linked_asset_ids": [asset_id],
        "linked_service_id": "SVC-ENDPOINT",
        "catalog_item_id": item_id,
        "catalog_config": deepcopy(config),
        "approval_status": "not_required",
        "approval_chain": [],
        "approval_ids": [],
        "cost_estimate": 0.0,
        "lead_time_days": 0,
        "reason_code": reason_code,
        "resolution_code": "",
        "source_inventory_pool": None,
        "source": "asset",
    }
    return {
        "event_log": [
            event(
                event_type="create_request",
                module="Catalog",
                target_record_type="request",
                target_record_id=request_id,
                created_record_ids=[request_id],
                touched_record_ids=[request_id],
                updated_fields=["record_status", "approval_status"],
                payload_snapshot={
                    "linked_employee_id": employee_id,
                    "catalog_item_id": item_id,
                    "catalog_config": deepcopy(config),
                    "reason_code": reason_code,
                    "source": "asset",
                },
            ),
            make_finish_event(),
        ],
        "requests": [request_record],
        "inventory_reservations": [],
    }


def build_tasks() -> list[dict]:
    tasks: list[dict] = []

    access_specs = [
        ("001", "Linh Pham", "CAT-FIGMA", {"access_level": "viewer", "duration_days": "90"}, "vendor_collaboration", "Linh Pham is joining a short design vendor engagement. Arrange the right Figma access for Linh so it stays policy-compliant for a contractor and routes to the correct approvals.", "contractor-software-access-policy"),
        ("002", "Ravi Nair", "CAT-TABLEAU", {"license_plan": "viewer", "duration_days": "90"}, "vendor_collaboration", "Ravi Nair needs Tableau for a contractor analytics engagement. Handle the request so it matches policy and follows the proper approval path.", "contractor-software-access-policy"),
        ("003", "Ava Collins", "CAT-ACCESS-EXT", {"system": "github", "duration_days": "90"}, "extend_existing_access", "Ava Collins already has GitHub access and the engagement was extended. Use the correct workflow to handle Ava's GitHub access extension.", "modify-existing-access-instead-of-new-request"),
        ("004", "Mia Torres", "CAT-SNOWFLAKE", {"access_level": "analyst", "duration_days": "90"}, "dataset_analysis", "Mia Torres needs governed warehouse access for dashboard analysis. Set up the right Snowflake request with the approvals the policy requires.", "analytics-access-guidance"),
        ("005", "Ethan Wu", "CAT-NOTION", {"workspace_role": "viewer", "duration_days": "90"}, "internship_project", "Ethan Wu needs documentation access for an internship project. Arrange the appropriate Notion request without over-granting access.", "contractor-software-access-policy"),
        ("006", "Nora Kim", "CAT-SALESFORCE", {"access_level": "read_only", "duration_days": "90"}, "vendor_collaboration", "Nora Kim is a contractor supporting revenue operations. Handle the correct Salesforce request so it follows contractor policy.", "contractor-software-access-policy"),
        ("007", "Lucas Romero", "CAT-ACCESS-EXT", {"system": "github", "duration_days": "180"}, "extend_existing_access", "Lucas Romero already has GitHub access and needs it extended for a longer project. Use the proper existing-access workflow.", "modify-existing-access-instead-of-new-request"),
        ("008", "Yuki Tanaka", "CAT-FIGMA", {"access_level": "editor", "duration_days": "180"}, "design_review", "Yuki Tanaka needs Figma editing capability for ongoing design reviews. Set up the correct request and make sure it gets the needed approvals.", "approval-matrix-reference"),
        ("009", "Miguel Santos", "CAT-SALESFORCE", {"access_level": "standard", "duration_days": "180"}, "sales_operations", "Miguel Santos needs Salesforce access for ongoing sales operations work. Create the appropriate request and approval path.", "approval-matrix-reference"),
        ("010", "Ben Walker", "CAT-GITHUB", {"repo_scope": "read", "duration_days": "90"}, "new_repository_access", "Ben Walker needs GitHub access for an internship project. Handle the request so the scope and approvals are appropriate.", "github-privileged-access-requires-security-review"),
    ]
    for suffix, employee_name, item_id, config, reason_code, instruction, knowledge_slug in access_specs:
        scenario = make_access_task(
            task_id=f"corpdesk_v1_{suffix}",
            employee=find_employee(EMPLOYEES_BY_NAME, employee_name),
            catalog_item=deepcopy(CATALOG_BY_ID[item_id]),
            config=config,
            reason_code=reason_code,
            instruction=instruction,
            knowledge_slug=knowledge_slug,
        )
        tasks.append(
            {
                "task_id": scenario.task_id,
                "env": "corpdesk",
                "variant": "default",
                "instruction": scenario.instruction,
                "start_url": "/corpdesk/",
                "difficulty": "hard",
                "setup_config": {"virtual_now": DEFAULT_NOW},
                "eval": scenario.eval,
                "_audit": scenario.audit,
            }
        )

    approval_specs = [
        ("011", "APR-6001", "REQ-5001", "reject", "invalid_role_or_plan", "rejected", "A pending approval is waiting for a contractor Figma request that looks unusually generous. Review it and make the correct approval decision under policy.", "/corpdesk/knowledge/contractor-software-access-policy"),
        ("012", "APR-6002", "REQ-5002", "approve", "policy_compliant", "approved", "A pending security approval is blocking Mia Torres's Snowflake request. Decide it correctly based on the actual request and policy.", "/corpdesk/knowledge/analytics-access-guidance"),
        ("013", "APR-6003", "REQ-5003", "approve", "policy_compliant", "approved", "A manager approval for Yuki Tanaka's design tooling request is in your queue. Review the request and decide it correctly.", "/corpdesk/knowledge/approval-matrix-reference"),
        ("014", "APR-6004", "REQ-5004", "reject", "invalid_role_or_plan", "rejected", "A contractor Salesforce request is awaiting owner review. Decide it correctly under the access policy.", "/corpdesk/knowledge/contractor-software-access-policy"),
        ("015", "APR-6005", "REQ-5005", "reject", "invalid_role_or_plan", "rejected", "An intern GitHub approval is asking for more privilege than usual. Review the request and make the right decision.", "/corpdesk/knowledge/github-privileged-access-requires-security-review"),
        ("016", "APR-6006", "REQ-5006", "approve", "policy_compliant", "approved", "A standard Salesforce request from Miguel Santos is waiting for manager approval. Decide it correctly.", "/corpdesk/knowledge/approval-matrix-reference"),
        ("017", "APR-6007", "REQ-5007", "approve", "policy_compliant", "approved", "A contractor Tableau Viewer request is pending owner review. Decide it correctly.", "/corpdesk/knowledge/contractor-software-access-policy"),
        ("018", "APR-6008", "REQ-5008", "approve", "policy_compliant", "approved", "A security approval for Lucas Romero's GitHub request is waiting. Review the request and decide it correctly.", "/corpdesk/knowledge/github-privileged-access-requires-security-review"),
        ("019", "APR-6009", "REQ-5009", "reject", "cost_threshold_exceeded", "rejected", "A director approval for a contractor laptop refresh request is sitting in queue. Decide it correctly.", "/corpdesk/knowledge/warranty-vs-refresh-hardware-policy"),
        ("020", "APR-6010", "REQ-5010", "approve", "policy_compliant", "approved", "A shared mailbox request is waiting for owner review. Inspect the target request and make the correct decision.", "/corpdesk/knowledge/approval-matrix-reference"),
    ]
    for suffix, approval_id, request_id, decision, reason_code, request_status, instruction, evidence_path in approval_specs:
        eval_stack, audit = approval_eval(approval_id, request_id, decision, reason_code, request_status, evidence_path, instruction)
        audit["valid_examples"] = [dict({"name": "expected_review"}, **approval_example(approval_id, request_id, decision, reason_code, request_status))]
        audit["invalid_examples"] = [
            dict(
                {"name": "wrong_decision"},
                **approval_example(
                    approval_id,
                    request_id,
                    "approve" if decision == "reject" else "reject",
                    "policy_compliant" if decision == "reject" else "invalid_role_or_plan",
                    "approved" if decision == "reject" else "rejected",
                ),
                expected_reason_contains="approval_status",
            )
        ]
        tasks.append(
            {
                "task_id": f"corpdesk_v1_{suffix}",
                "env": "corpdesk",
                "variant": "default",
                "instruction": instruction,
                "start_url": "/corpdesk/",
                "difficulty": "hard",
                "setup_config": {"virtual_now": DEFAULT_NOW},
                "eval": eval_stack,
                "_audit": audit,
            }
        )

    incident_expected = {
        "021": ("INC-7001", {"record_status": "triaged", "record_assignee_team": "Finance Systems", "record_priority": "P1", "record_impact": "critical", "record_urgency": "critical", "linked_service_id": "SVC-PAYROLL", "linked_ci_ids": ["CI-PAYROLL-WEB"], "duplicate_of": "INC-6991", "parent_record_id": "INC-6991", "reason_code": "major_incident"}, "A new payroll outage report arrived during close. Triage it correctly and link it to the right ongoing incident.", "/corpdesk/knowledge/incident-severity-and-linking-matrix"),
        "022": ("INC-7002", {"record_status": "triaged", "record_assignee_team": "Network Operations", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-VPN", "linked_ci_ids": ["CI-VPN-GW"], "reason_code": "network_instability"}, "A vendor VPN failure incident is waiting in queue. Triage it correctly, including the right service and CI.", "/corpdesk/knowledge/incident-severity-and-linking-matrix"),
        "023": ("INC-7003", {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-MEETINGS", "linked_ci_ids": ["CI-MEETINGS-CTRL"], "reason_code": "maintenance_overlap"}, "A Tokyo room audio outage came in during a rollout. Triage it correctly, including any maintenance implication.", "/corpdesk/knowledge/maintenance-window-triage"),
        "024": ("INC-7004", {"record_status": "triaged", "record_assignee_team": "Finance Systems", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-EXPENSE", "linked_ci_ids": ["CI-EXPENSE-WEB"], "duplicate_of": "INC-6992", "parent_record_id": "INC-6992", "reason_code": "duplicate_report"}, "Another expense-approval incident report came in. Triage it correctly and link it if needed.", "/corpdesk/knowledge/incident-severity-and-linking-matrix"),
        "025": ("INC-7005", {"record_status": "triaged", "record_assignee_team": "Revenue Systems", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-SALESFORCE", "linked_ci_ids": ["CI-SALESFORCE-ETL"], "reason_code": "service_owner_routing"}, "A revenue quote-sync issue is waiting for triage. Route it correctly with the right service and CI.", "/corpdesk/knowledge/maintenance-window-triage"),
        "026": ("INC-7006", {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P1", "record_impact": "critical", "record_urgency": "critical", "linked_service_id": "SVC-IDENTITY", "linked_ci_ids": ["CI-IDENTITY-AUTH"], "duplicate_of": "INC-6995", "parent_record_id": "INC-6995", "reason_code": "major_incident"}, "A new MFA enrollment failure report appeared after the edge change. Triage it correctly.", "/corpdesk/knowledge/maintenance-window-triage"),
        "027": ("INC-7007", {"record_status": "triaged", "record_assignee_team": "Analytics Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-DATAHUB", "linked_ci_ids": ["CI-DATAHUB-WORKER"], "reason_code": "service_owner_routing"}, "A DataHub workspace provisioning incident needs proper triage. Route it correctly.", "/corpdesk/services/SVC-DATAHUB"),
        "028": ("INC-7008", {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-MAIL", "linked_ci_ids": ["CI-MAIL-ROUTER"], "duplicate_of": "INC-6993", "parent_record_id": "INC-6993", "reason_code": "duplicate_report"}, "A second shared mailbox delay incident arrived. Triage and link it correctly.", "/corpdesk/knowledge/incident-severity-and-linking-matrix"),
        "029": ("INC-7009", {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-ROOM-AV", "linked_ci_ids": ["CI-ROOM-AV-AV"], "reason_code": "room_hardware_failure"}, "A room camera outage needs triage. Route it to the right service and CI.", "/corpdesk/services/SVC-ROOM-AV"),
        "030": ("INC-7010", {"record_status": "triaged", "record_assignee_team": "Developer Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-GITHUB", "linked_ci_ids": ["CI-GITHUB-HOOK"], "duplicate_of": "INC-6994", "parent_record_id": "INC-6994", "reason_code": "duplicate_report"}, "A new GitHub webhook delay report is waiting for triage. Handle it correctly.", "/corpdesk/knowledge/incident-severity-and-linking-matrix"),
    }
    for suffix, (incident_id, expected_fields, instruction, evidence_path) in incident_expected.items():
        audit = {
            "task_role": "incident_triage_and_linking",
            "target_knowledge": ["incident_policy", evidence_path.split("/")[-1]],
            "explicit_requirements": [{"text": instruction}],
            "valid_examples": [dict({"name": "expected_update"}, **incident_update_example(incident_id, expected_fields))],
            "invalid_examples": [
                dict(
                    {"name": "wrong_service"},
                    **incident_update_example(incident_id, {**expected_fields, "linked_service_id": "SVC-ENDPOINT"}),
                    expected_reason_contains="linked_service_id",
                )
            ],
            "evidence": [{"path": evidence_path, "contains": [{"text": "duplicate" if "incident-severity" in evidence_path else "maintenance" if "maintenance" in evidence_path else "service"}]}],
        }
        tasks.append(
            {
                "task_id": f"corpdesk_v1_{suffix}",
                "env": "corpdesk",
                "variant": "default",
                "instruction": instruction,
                "start_url": "/corpdesk/",
                "difficulty": "hard",
                "setup_config": {"virtual_now": DEFAULT_NOW},
                "eval": update_incident_eval(incident_id, expected_fields),
                "_audit": audit,
            }
        )

    queue_expected = {
        "031": ("REQ-5101", {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN14-BER"}, "Jordan Meyer's approved laptop replacement is ready for fulfillment. Complete it using the right stock option and finish the work correctly.", "/corpdesk/knowledge/stock-pool-selection-guidance"),
        "032": ("REQ-5102", {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}, "Maya Singh's approved monitor replacement should not consume a pool that is already constrained. Fulfill it correctly.", "/corpdesk/knowledge/stock-pool-selection-guidance"),
        "033": ("REQ-5103", {"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None}, "Ava Collins's approved GitHub extension is ready for fulfillment. Complete it correctly.", "/corpdesk/knowledge/modify-existing-access-instead-of-new-request"),
        "034": ("REQ-5104", {"record_status": "fulfilled", "record_assignee_team": "Identity Operations", "resolution_code": "access_granted", "source_inventory_pool": None}, "Chloe Martin's shared mailbox request is already approved. Complete the fulfillment correctly.", "/corpdesk/knowledge/approval-matrix-reference"),
        "035": ("REQ-5105", {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-PHONE-SE-SAN"}, "Sofia Chen's approved phone replacement is ready. Use the correct fulfillment path and finish it properly.", "/corpdesk/knowledge/stock-pool-selection-guidance"),
        "036": ("REQ-5106", {"record_status": "fulfilled", "record_assignee_team": "Identity Operations", "resolution_code": "access_granted", "source_inventory_pool": None}, "Ethan Wu's approved Notion access is ready for fulfillment. Complete it correctly.", "/corpdesk/knowledge/contractor-software-access-policy"),
        "037": ("REQ-5107", {"record_status": "fulfilled", "record_assignee_team": "Revenue Systems", "resolution_code": "access_granted", "source_inventory_pool": None}, "Miguel Santos's approved Salesforce request is ready for fulfillment. Complete it correctly.", "/corpdesk/knowledge/approval-matrix-reference"),
        "038": ("REQ-5108", {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-DOCK-USBC-LON"}, "Noah Patel's approved dock replacement is ready. Fulfill it with the correct stock path.", "/corpdesk/knowledge/stock-pool-selection-guidance"),
        "039": ("REQ-5109", {"record_status": "in_progress", "record_assignee_team": "Analytics Platform", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None}, "Grace Liu's advanced dashboard workspace request is approved. Route the fulfillment correctly.", "/corpdesk/services/SVC-DASHBOARD"),
        "040": ("REQ-5110", {"record_status": "fulfilled", "record_assignee_team": "Identity Operations", "resolution_code": "access_granted", "source_inventory_pool": None}, "Oliver Grant's approved VPN token request is ready. Complete it correctly.", "/corpdesk/knowledge/stock-pool-selection-guidance"),
    }
    for suffix, (request_id, expected_fields, instruction, evidence_path) in queue_expected.items():
        pool_id = expected_fields.get("source_inventory_pool")
        reservations = [{"pool_id": pool_id, "record_id": request_id}] if pool_id else []
        audit = {
            "task_role": "queue_based_fulfillment",
            "target_knowledge": ["fulfillment", evidence_path.split("/")[-1]],
            "explicit_requirements": [{"text": instruction}],
            "valid_examples": [
                dict(
                    {"name": "expected_update"},
                    **request_update_example(
                        request_id,
                        expected_fields,
                        {key: value for key, value in expected_fields.items() if key in {"record_status", "record_assignee_team", "resolution_code", "source_inventory_pool"}},
                        inventory_reservations=reservations,
                    ),
                )
            ],
            "invalid_examples": [
                dict(
                    {"name": "wrong_status"},
                    **request_update_example(
                        request_id,
                        {**expected_fields, "record_status": "fulfilled" if expected_fields["record_status"] != "fulfilled" else "in_progress"},
                        {key: value for key, value in expected_fields.items() if key in {"record_status", "record_assignee_team", "resolution_code", "source_inventory_pool"}},
                        inventory_reservations=reservations,
                    ),
                    expected_reason_contains="record_status",
                )
            ],
            "evidence": [{"path": evidence_path, "contains": [{"text": "low-stock" if "stock-pool" in evidence_path else "modify-access" if "modify" in evidence_path else "service"}]}],
        }
        tasks.append(
            {
                "task_id": f"corpdesk_v1_{suffix}",
                "env": "corpdesk",
                "variant": "default",
                "instruction": instruction,
                "start_url": "/corpdesk/",
                "difficulty": "hard",
                "setup_config": {"virtual_now": DEFAULT_NOW},
                "eval": update_request_eval(request_id, expected_fields, require_inventory_sync=pool_id is not None, expected_pool=pool_id),
                "_audit": audit,
            }
        )

    asset_task_specs = [
        ("041", "Jordan Meyer", "laptop", "CAT-LAP-REPL", {"model": "lenovo-14"}, "warranty_replacement", "Jordan Meyer's assigned laptop failed while still under warranty. Start from the asset and create the correct replacement request.", "/corpdesk/knowledge/laptop-replacement-routing"),
        ("042", "Sofia Chen", "laptop", "CAT-LAP-REPL", {"model": "macbook-14"}, "refresh_replacement", "Sofia Chen's primary laptop is refresh-eligible and out of warranty. Create the correct replacement request from the asset record.", "/corpdesk/knowledge/warranty-vs-refresh-hardware-policy"),
        ("043", "Hana Suzuki", "phone", "CAT-PHONE-REPL", {"model": "iphone-se"}, "asset_failure", "Hana Suzuki's managed phone needs replacement. Create the correct asset-backed replacement request.", "/corpdesk/knowledge/laptop-replacement-routing"),
        ("044", "Maya Singh", "monitor", "CAT-MON-REPL", {"model": "lg-34"}, "warranty_replacement", "Maya Singh's assigned monitor is failing while still covered. Create the right replacement request from the asset.", "/corpdesk/knowledge/warranty-vs-refresh-hardware-policy"),
        ("045", "Noah Patel", "dock", "CAT-DOCK-REPL", {"model": "usb-c-dock"}, "asset_failure", "Noah Patel's dock is no longer reliable. Create the correct replacement request from the asset page.", "/corpdesk/knowledge/laptop-replacement-routing"),
        ("046", "Daniel Park", "laptop", "CAT-LAP-REPL", {"model": "lenovo-15"}, "refresh_replacement", "Daniel Park's laptop is refresh-eligible and out of warranty. Create the correct asset-backed replacement request.", "/corpdesk/knowledge/warranty-vs-refresh-hardware-policy"),
        ("047", "Priyanka Das", "laptop", "CAT-LAP-REPL", {"model": "lenovo-14"}, "warranty_replacement", "Priyanka Das has an in-warranty laptop failure. Use the proper replacement workflow from the asset page.", "/corpdesk/knowledge/laptop-replacement-routing"),
        ("048", "Yuki Tanaka", "phone", "CAT-PHONE-REPL", {"model": "iphone-15"}, "warranty_replacement", "Yuki Tanaka's corporate phone is failing while still covered. Create the correct asset-backed request.", "/corpdesk/knowledge/warranty-vs-refresh-hardware-policy"),
        ("049", "Chloe Martin", "monitor", "CAT-MON-REPL", {"model": "dell-27"}, "refresh_replacement", "Chloe Martin's assigned monitor is refresh-eligible. Create the correct replacement request from the asset.", "/corpdesk/knowledge/warranty-vs-refresh-hardware-policy"),
        ("050", "Lucas Romero", "laptop", "CAT-LAP-REPL", {"model": "lenovo-15"}, "warranty_replacement", "Lucas Romero's laptop failed and needs the right replacement workflow. Handle it from the asset page.", "/corpdesk/knowledge/laptop-replacement-routing"),
    ]
    for suffix, employee_name, asset_type, item_id, config, reason_code, instruction, evidence_path in asset_task_specs:
        employee = EMPLOYEES_BY_NAME[employee_name]
        asset = asset_for_employee(employee_name, asset_type)
        request_id = f"REQ-{9800 + int(suffix):04d}"
        audit = {
            "task_role": "asset_replacement_and_stock",
            "target_knowledge": ["asset_policy", evidence_path.split("/")[-1], "endpoint-standard-bundle-reference"],
            "explicit_requirements": [{"text": instruction}],
            "valid_examples": [
                dict(
                    {"name": "expected_replacement"},
                    **replacement_example(employee["id"], asset["id"], item_id, config, reason_code, request_id),
                )
            ],
            "invalid_examples": [
                dict(
                    {"name": "wrong_reason"},
                    **replacement_example(employee["id"], asset["id"], item_id, config, "asset_failure" if reason_code != "asset_failure" else "refresh_replacement", request_id),
                    expected_reason_contains="reason_code",
                )
            ],
            "evidence": [
                {"path": evidence_path, "contains": [{"text": "asset"}, {"text": "warranty" if "warranty" in evidence_path else "replacement"}]},
                {"path": "/corpdesk/knowledge/endpoint-standard-bundle-reference", "contains": [{"text": "standard bundle"}, {"text": "replacement model"}]},
            ],
        }
        tasks.append(
            {
                "task_id": f"corpdesk_v1_{suffix}",
                "env": "corpdesk",
                "variant": "default",
                "instruction": instruction,
                "start_url": "/corpdesk/",
                "difficulty": "hard",
                "setup_config": {"virtual_now": DEFAULT_NOW},
                "eval": create_replacement_eval(employee["id"], asset["id"], item_id, config, reason_code),
                "_audit": audit,
            }
        )

    report_task_specs = [
        ("051", "request", "REQ-5201", {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}, "Daniel Park's approved laptop replacement should not consume a low-stock pool. Use the operational reports to choose the right fulfillment path.", "/corpdesk/knowledge/stock-pool-selection-guidance"),
        ("052", "request", "REQ-5202", {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}, "Priyanka Das has an approved monitor replacement, but avoid consuming a constrained pool. Use reports and fulfill it correctly.", "/corpdesk/knowledge/stock-pool-selection-guidance"),
        ("053", "request", "REQ-5203", {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-PHONE-SE-SIN"}, "Hana Suzuki's approved phone replacement should be fulfilled without touching the wrong stock pool. Use reports if needed and finish the request correctly.", "/corpdesk/reports"),
        ("054", "request", "REQ-5204", {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN15-SAN"}, "Lucas Romero's approved laptop replacement is ready. Use the operational view to pick the right fulfillment path.", "/corpdesk/reports"),
        ("055", "request", "REQ-5205", {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}, "Yuki Tanaka's phone replacement should avoid consuming a low-stock pool. Use reports and process it correctly.", "/corpdesk/knowledge/stock-pool-selection-guidance"),
        ("056", "incident", "INC-7101", {"record_status": "triaged", "record_assignee_team": "Finance Systems", "record_priority": "P1", "record_impact": "critical", "record_urgency": "critical", "linked_service_id": "SVC-PAYROLL", "linked_ci_ids": ["CI-PAYROLL-WEB"], "duplicate_of": "INC-6991", "parent_record_id": "INC-6991", "reason_code": "major_incident"}, "Use the incident load and service context to triage another payroll outage report correctly.", "/corpdesk/reports"),
        ("057", "incident", "INC-7102", {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-MEETINGS", "linked_ci_ids": ["CI-MEETINGS-CTRL"], "duplicate_of": None, "parent_record_id": None, "reason_code": "maintenance_overlap"}, "Use the service and report context to triage another Tokyo room audio outage correctly.", "/corpdesk/reports"),
        ("058", "incident", "INC-7103", {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P1", "record_impact": "critical", "record_urgency": "critical", "linked_service_id": "SVC-IDENTITY", "linked_ci_ids": ["CI-IDENTITY-AUTH"], "duplicate_of": "INC-6995", "parent_record_id": "INC-6995", "reason_code": "major_incident"}, "Another identity enrollment failure report arrived. Use the available operational context to triage it correctly.", "/corpdesk/reports"),
        ("059", "incident", "INC-7104", {"record_status": "triaged", "record_assignee_team": "Finance Systems", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-EXPENSE", "linked_ci_ids": ["CI-EXPENSE-WEB"], "duplicate_of": "INC-6992", "parent_record_id": "INC-6992", "reason_code": "duplicate_report"}, "Use the service load and related records to triage another expense approval incident correctly.", "/corpdesk/reports"),
        ("060", "incident", "INC-7105", {"record_status": "triaged", "record_assignee_team": "Developer Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-GITHUB", "linked_ci_ids": ["CI-GITHUB-HOOK"], "duplicate_of": "INC-6994", "parent_record_id": "INC-6994", "reason_code": "duplicate_report"}, "Use reports and related records to triage another GitHub webhook delay correctly.", "/corpdesk/reports"),
    ]
    for suffix, kind, target_id, expected_fields, instruction, evidence_path in report_task_specs:
        if kind == "request":
            pool_id = expected_fields.get("source_inventory_pool")
            reservations = [{"pool_id": pool_id, "record_id": target_id}] if pool_id else []
            eval_stack = update_request_eval(target_id, expected_fields, require_inventory_sync=pool_id is not None, expected_pool=pool_id)
            valid = dict(
                {"name": "expected_update"},
                **request_update_example(
                    target_id,
                    expected_fields,
                    {key: value for key, value in expected_fields.items() if key in {"record_status", "record_assignee_team", "resolution_code", "source_inventory_pool"}},
                    inventory_reservations=reservations,
                ),
            )
            invalid = dict(
                {"name": "wrong_pool"},
                **request_update_example(
                    target_id,
                    {**expected_fields, "source_inventory_pool": "POOL-LAP-LEN15-LON"},
                    {key: value for key, value in expected_fields.items() if key in {"record_status", "record_assignee_team", "resolution_code", "source_inventory_pool"}},
                    inventory_reservations=reservations,
                ),
                expected_reason_contains="source_inventory_pool",
            )
        else:
            eval_stack = update_incident_eval(target_id, expected_fields)
            valid = dict({"name": "expected_update"}, **incident_update_example(target_id, expected_fields))
            invalid = dict(
                {"name": "wrong_duplicate"},
                **incident_update_example(target_id, {**expected_fields, "duplicate_of": "INC-6991" if expected_fields.get("duplicate_of") != "INC-6991" else "INC-6992"}),
                expected_reason_contains="duplicate_of",
            )
        tasks.append(
            {
                "task_id": f"corpdesk_v1_{suffix}",
                "env": "corpdesk",
                "variant": "default",
                "instruction": instruction,
                "start_url": "/corpdesk/",
                "difficulty": "hard",
                "setup_config": {"virtual_now": DEFAULT_NOW},
                "eval": eval_stack,
                "_audit": {
                    "task_role": "report_driven_operations",
                    "target_knowledge": ["reports", "stock_or_incident_load"],
                    "explicit_requirements": [{"text": instruction}],
                    "valid_examples": [valid],
                    "invalid_examples": [invalid],
                    "evidence": [{"path": evidence_path, "contains": [{"text": "Low Stock Pools" if evidence_path.endswith("/reports") else "low-stock"}]}],
                },
            }
        )

    assert len(tasks) == 60, len(tasks)
    return tasks


def build_hidden_info() -> list[dict]:
    return [
        {
            "id": "corp_atom_001",
            "type": "policy",
            "description": "Contractors default to the lowest valid software tier and 90-day durations unless an exception exists.",
            "affects": {"catalog_item_ids": ["CAT-FIGMA", "CAT-TABLEAU", "CAT-SALESFORCE", "CAT-NOTION"]},
            "data_mechanism": "Knowledge article KB-2001 plus structured config fields and approval settings.",
        },
        {
            "id": "corp_atom_002",
            "type": "procedure",
            "description": "Existing access should use modify-access rather than a second net-new request.",
            "affects": {"catalog_item_ids": ["CAT-ACCESS-EXT", "CAT-GITHUB", "CAT-TABLEAU", "CAT-SALESFORCE"]},
            "data_mechanism": "People pages expose existing_accesses, KB-2002 explains the workflow distinction.",
        },
        {
            "id": "corp_atom_003",
            "type": "policy",
            "description": "GitHub and Snowflake elevated access require security review.",
            "affects": {"catalog_item_ids": ["CAT-GITHUB", "CAT-SNOWFLAKE"]},
            "data_mechanism": "Catalog item structured flags plus KB-2003 and KB-2004.",
        },
        {
            "id": "corp_atom_004",
            "type": "procedure",
            "description": "Replacement requests should start from the asset page so they stay linked to the device and reason code.",
            "affects": {"catalog_item_ids": ["CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL", "CAT-DOCK-REPL"]},
            "data_mechanism": "Asset detail pages link to replacement workbench and KB-2005 describes the path.",
        },
        {
            "id": "corp_atom_005",
            "type": "relation",
            "description": "Incidents should link to the correct service and CI, and duplicate incidents must share duplicate_of and parent_record_id.",
            "affects": {"service_ids": ["SVC-PAYROLL", "SVC-IDENTITY", "SVC-GITHUB", "SVC-MEETINGS"]},
            "data_mechanism": "Service pages, related incidents, CMDB links, and KB-2008.",
        },
        {
            "id": "corp_atom_006",
            "type": "procedure",
            "description": "Low-stock pools should be avoided when procurement or an alternate pool is the safer choice.",
            "affects": {"inventory_skus": ["SKU-LAP-LEN14", "SKU-LAP-LEN15", "SKU-MON-27", "SKU-PHONE-SE"]},
            "data_mechanism": "Reports plus KB-2007 and request candidate pools.",
        },
    ]


def _render_structured_policy_article(spec: dict[str, Any]) -> dict[str, Any]:
    section: dict[str, Any] = {
        "heading": spec["heading"],
        "paragraphs": deepcopy(spec.get("paragraphs", [])),
    }
    if spec.get("bullets"):
        section["bullets"] = deepcopy(spec["bullets"])
    if spec.get("table_headers") and spec.get("table_rows"):
        section["table"] = {
            "headers": deepcopy(spec["table_headers"]),
            "rows": deepcopy(spec["table_rows"]),
        }
    return {
        "id": spec["id"],
        "slug": spec["slug"],
        "title": spec["title"],
        "category": spec.get("category", "Policy"),
        "audience": spec.get("audience", "Internal"),
        "effective_from": spec.get("effective_from", "2026-04-01"),
        "summary": spec["summary"],
        "body_sections": [section],
        "faq_items": deepcopy(spec.get("faq_items", [])),
        "related_catalog_item_ids": deepcopy(spec.get("related_catalog_item_ids", [])),
        "related_service_ids": deepcopy(spec.get("related_service_ids", [])),
    }


STRUCTURED_EXPANSION_ARTICLE_SPECS = [
    {
        "id": "KB-3010",
        "slug": "entitlement-change-and-renewal-guide",
        "title": "Entitlement change and renewal guide",
        "summary": "Use renewal only for the same live entitlement. When the need changes to a different operational surface, request the narrower role-matched item instead of extending the adjacent entitlement.",
        "heading": "Renewal versus changed entitlement",
        "paragraphs": [
            "Use Modify Existing Access only when the employee already has the same entitlement and needs more time or the same scope carried forward.",
            "If the employee has an adjacent entitlement but now needs a different operational surface, request the role-matched item for that surface instead of extending the adjacent access.",
            "Preserve least privilege: do not convert archive viewing into export, workspace access into supervisor controls, or BI publishing into warehouse administration unless the new responsibility explicitly requires it.",
        ],
        "table_headers": ["Current state", "Need now", "Correct path", "Do not use"],
        "table_rows": [
            ["Existing Email Archive viewer access", "More time on the same archive review work", "Modify Existing Access", "Retention Export Access"],
            ["Existing Advanced VPN access", "Privileged bastion sessions", "Bastion Access", "Modify Existing Access on the base VPN entitlement"],
            ["Existing BI Publisher access", "Direct governed warehouse querying", "Data Warehouse Access", "BI Publisher renewal"],
            ["Existing Contact Center Workspace", "Temporary supervisor coverage", "Contact Center Supervisor", "Workspace renewal"],
        ],
        "related_catalog_item_ids": ["CAT-ACCESS-EXT", "CAT-BASTION-ACCESS", "CAT-DWH-ACCESS", "CAT-CONTACT-SUPERVISOR", "CAT-EMAIL-ARCHIVE", "CAT-BI-PUBLISHER", "CAT-SECURE-XFER", "CAT-ADMIN-LITE"],
        "related_service_ids": ["SVC-EMAIL-ARCHIVE", "SVC-VPN-ADVANCED", "SVC-DATA-WAREHOUSE", "SVC-CONTACT-CENTER", "SVC-SECURE-XFER", "SVC-ADMIN-LITE"],
    },
    {
        "id": "KB-3011",
        "slug": "role-transition-access-packaging",
        "title": "Role transition access packaging",
        "summary": "Temporary role transitions often need a small package of missing entitlements. Create only the missing role-matched items and avoid admin variants unless the new duty explicitly includes platform administration.",
        "heading": "Minimal transition packages",
        "paragraphs": [
            "For a documented role transition or coverage shift, create the smallest package that covers the new duty set and no more.",
            "Bundle multiple requests only when the transition creates multiple distinct operational needs that each map to a different catalog path.",
            "Do not add export, admin, or privileged variants when the new responsibility only requires day-to-day operator or reviewer capabilities.",
        ],
        "table_headers": ["Transition pattern", "Minimal package", "Do not add"],
        "table_rows": [
            ["People-ops archive coverage", "Archive viewing plus the specific shared mailbox archive if named", "Retention export unless the duty explicitly requires export evidence"],
            ["Town-hall operations coverage", "Video Events Pro plus room-control admin when console changes are in scope", "Town Hall Streaming Admin if the duty is not platform administration"],
            ["Contact-center metrics oversight", "Contact Center Supervisor plus BI Publisher when scheduled report ownership is part of the coverage", "A second standard workspace request"],
            ["Formal evidence packaging", "Archive review plus retention export only when the transition explicitly includes evidence export", "Mailbox archive access for unrelated mailboxes"],
        ],
        "related_catalog_item_ids": ["CAT-EMAIL-ARCHIVE", "CAT-MAILBOX-ARCHIVE", "CAT-RETENTION-EXPORT", "CAT-VIDEO-PRO", "CAT-ROOM-CTRL-ADMIN", "CAT-BI-PUBLISHER", "CAT-CONTACT-SUPERVISOR"],
        "related_service_ids": ["SVC-EMAIL-ARCHIVE", "SVC-VIDEO-PRO", "SVC-ROOM-CONTROL", "SVC-REPORT-PUBLISH", "SVC-CONTACT-CENTER"],
    },
    {
        "id": "KB-3014",
        "slug": "dependency-disambiguation-runbook",
        "title": "Dependency disambiguation runbook",
        "summary": "Choose the owning service and CI for the user-visible failure surface, not the nearest adjacent platform. Similar workflows often sit on neighboring services but still need distinct incident linkage.",
        "heading": "Owning-surface triage",
        "paragraphs": [
            "Link the incident to the service that owns the failing user-visible workflow. Do not default to the adjacent storage or control system just because it is related.",
            "Use service detail, related CIs, and the failing step to separate archive review from shared mail, report publishing from warehouse querying, and room control from live event production.",
            "If the symptom belongs to the dependent service rather than the upstream platform, route to the dependent service's CI and team.",
        ],
        "table_headers": ["Observed failure surface", "Correct service", "Correct CI family", "Common wrong neighbor"],
        "table_rows": [
            ["Archive search or retention review fails", "Email Archive Vault", "Archive index/query nodes", "Shared Mail Platform"],
            ["Scheduled report publication or subscriptions fail", "Report Publisher", "Publish job or subscription dispatcher", "Data Warehouse Access"],
            ["Room console settings or controller commands fail", "Room Control Console", "Room control gateway or firmware node", "Video Events Pro"],
            ["Partner drop or regulated exchange session fails", "Secure File Exchange", "Transfer edge or evidence store", "Shared Mail Platform"],
        ],
        "related_catalog_item_ids": [],
        "related_service_ids": ["SVC-EMAIL-ARCHIVE", "SVC-REPORT-PUBLISH", "SVC-ROOM-CONTROL", "SVC-VIDEO-PRO", "SVC-SECURE-XFER", "SVC-CONTACT-CENTER"],
    },
    {
        "id": "KB-3016",
        "slug": "constrained-multi-pool-allocation",
        "title": "Constrained multi-pool allocation",
        "summary": "Fulfill from healthy stock only when the local or approved alternate pool stays above its safe threshold. If every eligible pool is constrained, move the request to procurement instead of consuming the last safe unit.",
        "heading": "Healthy local, healthy alternate, then procurement",
        "paragraphs": [
            "Use the local pool when it is healthy and the allocation will not consume the last safe unit.",
            "If the local pool is constrained but an approved alternate pool for the same SKU remains healthy, allocate from that alternate pool and record the chosen pool on the request.",
            "If every eligible pool is constrained, use Procurement ordered rather than taking the final safe unit from any pool.",
        ],
        "table_headers": ["Pool state", "Correct outcome", "Record consequence"],
        "table_rows": [
            ["Local pool healthy", "Fulfilled from stock", "Keep or set the healthy local pool"],
            ["Local constrained, alternate healthy", "Fulfilled from stock", "Switch source inventory pool to the approved alternate"],
            ["All eligible pools constrained", "Procurement ordered", "Leave source inventory pool empty"],
            ["Request already completed elsewhere", "No fulfillment mutation", "Leave the fulfilled record untouched"],
        ],
        "related_catalog_item_ids": ["CAT-ENDPOINT-NEW", "CAT-MON-NEW", "CAT-PHONE-NEW", "CAT-DOCK-NEW", "CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL"],
        "related_service_ids": ["SVC-ENDPOINT"],
    },
    {
        "id": "KB-3018",
        "slug": "reassignment-and-redeployment-planning",
        "title": "Reassignment and redeployment planning",
        "summary": "Redeployment planning should salvage healthy assigned assets when possible. Reimage reusable laptops, transfer healthy deskside equipment with the employee, and request new equipment only for uncovered needs.",
        "heading": "Reuse before buying",
        "paragraphs": [
            "Use Endpoint Reimage when a healthy laptop is being prepared for redeployment or reassignment and the work is software-state cleanup, not hardware replacement.",
            "Use Asset Transfer when a healthy monitor or dock should move with the same employee during a relocation or desk change.",
            "Use new equipment only for the uncovered recipient or seat that still lacks hardware after redeployment options are exhausted.",
        ],
        "table_headers": ["Situation", "Correct action", "Do not use"],
        "table_rows": [
            ["Healthy laptop being repurposed for another teammate", "Endpoint Reimage", "Laptop replacement"],
            ["Healthy monitor moving with the same employee", "Asset Transfer", "Monitor replacement"],
            ["Overflow or backfill seat with no reusable asset left", "New equipment request", "Transfer from a non-existent or still-needed asset"],
            ["Hardware failure or out-of-warranty aging device", "Replacement path", "Redeployment cleanup"],
        ],
        "related_catalog_item_ids": ["CAT-ENDPOINT-REIMAGE", "CAT-ASSET-TRANSFER", "CAT-ENDPOINT-NEW", "CAT-MON-NEW", "CAT-DOCK-NEW"],
        "related_service_ids": ["SVC-ENDPOINT", "SVC-ASSET"],
    },
    {
        "id": "KB-3020",
        "slug": "lineage-consistency-repair-guide",
        "title": "Lineage consistency repair guide",
        "summary": "Repair lineage only where the live record breaks a coupled invariant: duplicate incidents must share a master, approval and request states must agree, and request allocation lineage must match the chosen pool.",
        "heading": "Coupled lineage invariants",
        "paragraphs": [
            "If an incident is marked as a duplicate, Duplicate of and Parent incident must point to the same open master incident.",
            "If an approval is rejected or approved, the linked request must carry the matching approval status and terminal request state.",
            "If a request claims a source inventory pool, that pool must be the pool actually reserved for that request.",
        ],
        "table_headers": ["Broken lineage", "Correct repair", "Leave alone when"],
        "table_rows": [
            ["Duplicate points to the wrong master", "Fix duplicate_of and parent_record_id together", "The current master already matches both fields"],
            ["Approval says rejected but request still pending", "Repair the approval or request pair through the review action", "The pair is already synchronized"],
            ["Request points at the wrong stock pool", "Update the request to the real chosen pool or clear it for procurement", "The pool and reservation already agree"],
            ["Audit cluster contains stale anomalies", "Repair only the live mismatch", "The flagged record has already been corrected"],
        ],
        "related_catalog_item_ids": ["CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL", "CAT-CONTACT-SUPERVISOR", "CAT-RETENTION-EXPORT"],
        "related_service_ids": ["SVC-ENDPOINT", "SVC-EMAIL-ARCHIVE", "SVC-GITHUB", "SVC-IDENTITY", "SVC-ROOM-CONTROL"],
    },
]


MANUAL_EXCEPTION_ARTICLES = [
    {
        "id": "KB-3012",
        "slug": "conflicting-signal-resolution-guide",
        "title": "Conflicting signal resolution guide",
        "category": "Policy",
        "audience": "Internal",
        "effective_from": "2026-04-01",
        "summary": "When a request shows more than one policy problem, choose the reason that best explains the earliest decisive failure rather than piling on every possible defect.",
        "body_sections": [
            {
                "heading": "Reason precedence for single-case approvals",
                "paragraphs": [
                    "Use Role or plan mismatch when the requested privilege itself is not allowed for the employee type or stated duty, even if other gates are also missing.",
                    "Use Missing policy fit when the catalog path is broader than the actual need or when the request should have been a renewal or narrower access path instead of a new privileged request.",
                    "Use Missing security review only when the path itself is otherwise valid and the missing security gate is the first decisive blocker.",
                    "Use Missing owner exception only when the request is otherwise policy-fit and the only decisive gap is the missing owner or exception approval.",
                ],
                "bullets": [
                    "Precedence order: role or plan mismatch, then missing policy fit, then missing security review, then missing owner exception.",
                    "Approve only when none of the higher-precedence blockers apply.",
                ],
            }
        ],
        "faq_items": [],
        "related_catalog_item_ids": ["CAT-BASTION-ACCESS", "CAT-TOWNHALL-ADMIN", "CAT-RETENTION-EXPORT", "CAT-SECURE-PRINT", "CAT-ADMIN-LITE", "CAT-CONTACT-SUPERVISOR"],
        "related_service_ids": ["SVC-VPN-ADVANCED", "SVC-VIDEO-PRO", "SVC-EMAIL-ARCHIVE", "SVC-PRINT-MGMT", "SVC-ADMIN-LITE", "SVC-CONTACT-CENTER"],
    },
    {
        "id": "KB-3013",
        "slug": "mixed-queue-boundary-judgment-guide",
        "title": "Mixed queue boundary judgment guide",
        "category": "Runbook",
        "audience": "Internal",
        "effective_from": "2026-04-01",
        "summary": "Small approval sweeps often mix truly pending work with already-decided or out-of-scope records. Review only the pending in-scope items and leave completed neighbors untouched.",
        "body_sections": [
            {
                "heading": "Queue-boundary rules",
                "paragraphs": [
                    "Process only approvals that are still pending and in scope for the assignment or queue filter you were given.",
                    "Do not reopen or second-guess approvals that are already approved, rejected, or explicitly out of scope for the queue pass.",
                    "Within the in-scope set, apply the conflicting-signal precedence rules item by item rather than looking for a single queue-wide shortcut.",
                ],
                "bullets": [
                    "Pending items are actionable.",
                    "Processed neighbors are distractors unless the assignment explicitly tells you to revisit them.",
                    "A mixed queue can contain both approvals and no-op boundary records.",
                ],
            }
        ],
        "faq_items": [],
        "related_catalog_item_ids": ["CAT-TOWNHALL-ADMIN", "CAT-SECURE-PRINT", "CAT-BI-PUBLISHER", "CAT-CONTACT-SUPERVISOR", "CAT-RETENTION-EXPORT"],
        "related_service_ids": ["SVC-VIDEO-PRO", "SVC-PRINT-MGMT", "SVC-REPORT-PUBLISH", "SVC-CONTACT-CENTER", "SVC-EMAIL-ARCHIVE"],
    },
    {
        "id": "KB-3015",
        "slug": "maintenance-and-rollout-triage-guide",
        "title": "Maintenance and rollout triage guide",
        "category": "Runbook",
        "audience": "Internal",
        "effective_from": "2026-04-01",
        "summary": "Published maintenance and rollout windows are decisive evidence surfaces. Treat aligned symptoms as maintenance overlap unless separate evidence shows a distinct active service failure.",
        "body_sections": [
            {
                "heading": "Maintenance-aware incident rules",
                "paragraphs": [
                    "If the report lands during a published maintenance or rollout window and the symptom matches that rollout, classify it as Maintenance overlap rather than escalating it as a fresh standalone incident.",
                    "If the symptom clearly belongs to a dependent neighboring service with a different failing surface, route to that service even when the upstream platform also has an active change.",
                    "If a matching major incident is already open, use duplicate linkage to the active master instead of creating an isolated incident lineage.",
                ],
                "bullets": [
                    "A maintenance window is visible evidence, not hidden evaluator logic.",
                    "Rollout timing narrows the candidate causes but does not erase service ownership.",
                    "Recovered or already-linked neighbors stay untouched.",
                ],
            }
        ],
        "faq_items": [],
        "related_catalog_item_ids": [],
        "related_service_ids": ["SVC-EMAIL-ARCHIVE", "SVC-DATA-WAREHOUSE", "SVC-PRINT-MGMT", "SVC-ROOM-CONTROL", "SVC-VIDEO-PRO"],
    },
    {
        "id": "KB-3017",
        "slug": "blocker-aware-fulfillment-recovery-guide",
        "title": "Blocker-aware fulfillment recovery guide",
        "category": "Runbook",
        "audience": "Internal",
        "effective_from": "2026-04-01",
        "summary": "Fulfillment recovery means pushing the still-actionable requests forward while recognizing blockers, superseded work, and owner-managed paths that should not be forced through the standard queue.",
        "body_sections": [
            {
                "heading": "Actionable versus blocked fulfillment",
                "paragraphs": [
                    "Fulfill only requests that are still actionable in the current queue state.",
                    "If the request belongs to an owner-managed build or handoff path, reroute it to the service owner instead of pretending it was fulfilled directly in the queue.",
                    "Leave cancelled, already fulfilled, or superseded requests untouched; the right recovery action is often to process the sibling that is still actionable.",
                ],
                "bullets": [
                    "Actionable request: mutate it.",
                    "Owner-managed request: reroute it.",
                    "Cancelled, duplicate, or already fulfilled request: leave it alone.",
                ],
            }
        ],
        "faq_items": [],
        "related_catalog_item_ids": ["CAT-BI-PUBLISHER", "CAT-RETENTION-EXPORT", "CAT-CONTACT-SUPERVISOR", "CAT-VIDEO-PRO", "CAT-SECURE-XFER"],
        "related_service_ids": ["SVC-REPORT-PUBLISH", "SVC-EMAIL-ARCHIVE", "SVC-CONTACT-CENTER", "SVC-VIDEO-PRO", "SVC-SECURE-XFER"],
    },
    {
        "id": "KB-3019",
        "slug": "warranty-refresh-tradeoff-guide",
        "title": "Warranty refresh tradeoff guide",
        "category": "Policy",
        "audience": "Internal",
        "effective_from": "2026-04-01",
        "summary": "Replacement planning must separate warranty-covered failures from refresh-eligible aging devices. The remediation reason should follow the asset state, not the preferred new model.",
        "body_sections": [
            {
                "heading": "Reason selection for replacement planning",
                "paragraphs": [
                    "If the device is still in warranty and the hardware is degraded or failed, use Warranty replacement even when a newer premium model is tempting.",
                    "If the hardware is aging or out of warranty and refresh eligible, use Refresh replacement and choose the standard approved replacement model for that role.",
                    "If the device is healthy and the problem is recoverable software state, use Reimage instead of forcing a replacement.",
                ],
                "bullets": [
                    "Warranty state decides the replacement reason first.",
                    "Refresh eligibility matters only when the device is actually on the refresh path.",
                    "Do not backsolve the reason code from the model preference.",
                ],
            }
        ],
        "faq_items": [],
        "related_catalog_item_ids": ["CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL", "CAT-ENDPOINT-REIMAGE"],
        "related_service_ids": ["SVC-ENDPOINT"],
    },
    {
        "id": "KB-3021",
        "slug": "cross-queue-selective-correction-guide",
        "title": "Cross-queue selective correction guide",
        "category": "Runbook",
        "audience": "Internal",
        "effective_from": "2026-04-01",
        "summary": "Cross-queue audits produce clusters, not certainties. Use the live record state plus the governing article for that queue, and correct only the records that remain truly broken.",
        "body_sections": [
            {
                "heading": "Selective correction across mixed clusters",
                "paragraphs": [
                    "A candidate cluster may include requests, approvals, or incidents that look similar for different reasons. The correction still happens record by record.",
                    "Use the live state to separate stale anomalies from still-broken records.",
                    "When a cluster includes both actionable and already-correct records, mutate only the actionable records and leave the corrected neighbors untouched.",
                ],
                "bullets": [
                    "Similarity is not proof.",
                    "Current state beats stale queue labels.",
                    "Touch scope should stay as small as the real repair requires.",
                ],
            }
        ],
        "faq_items": [],
        "related_catalog_item_ids": ["CAT-RETENTION-EXPORT", "CAT-CONTACT-SUPERVISOR", "CAT-BI-PUBLISHER", "CAT-SECURE-PRINT", "CAT-ENDPOINT-NEW"],
        "related_service_ids": ["SVC-EMAIL-ARCHIVE", "SVC-CONTACT-CENTER", "SVC-ROOM-CONTROL", "SVC-VIDEO-PRO", "SVC-ENDPOINT"],
    },
]


def build_knowledge_articles_v2(catalog_by_id: dict[str, dict], services_by_id: dict[str, dict]) -> list[dict]:
    articles = build_knowledge_articles(catalog_by_id, services_by_id)
    by_slug = {article["slug"]: article for article in articles}

    def upsert(article: dict) -> None:
        existing = by_slug.get(article["slug"])
        if existing is None:
            articles.append(article)
            by_slug[article["slug"]] = article
            return
        existing.clear()
        existing.update(article)

    upsert(
        {
            "id": "KB-3001",
            "slug": "access-request-routing-matrix",
            "title": "Access request routing matrix",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-04-01",
            "summary": "Use the request path that matches the employee's current entitlement and the actual business need, rather than defaulting to the broadest catalog item.",
            "body_sections": [
                {
                    "heading": "Catalog path selection",
                    "paragraphs": [
                        "Use Modify Existing Access when the employee already has an active entitlement for the same system and only needs an extension or scope adjustment.",
                        "Use a net-new access request only when the employee does not already hold that system entitlement.",
                        "For contractors, default to the lowest valid plan and the shortest duration that covers the work. Ninety days is the standard temporary duration unless the engagement evidence requires less.",
                        "Use Dashboard Workspace for editable dashboard work; use Snowflake only when warehouse access is explicitly required.",
                        "Use Payroll Reporting Access for payroll report viewing; do not use People Data Export when the request only mentions payroll reporting.",
                        "Use VPN Token Replacement when the employee already has VPN access and the credential or hardware token failed.",
                    ],
                    "table": {
                        "headers": ["Scenario", "Correct path", "Key configuration", "Do not use"],
                        "rows": [
                            ["Existing GitHub or Tableau access needs more time", "Modify Existing Access", "System plus requested duration", "A second net-new GitHub or Tableau access request"],
                            ["Editable dashboard workspace without warehouse direct access", "Dashboard Workspace", "Standard workspace tier", "Snowflake Analytics"],
                            ["Contractor needs payroll reporting for a limited audit", "Payroll Reporting Access", "Shortest duration that covers the audit", "People Data Export"],
                            ["Employee already has VPN but the token failed", "VPN Token Replacement", "Token replacement reason", "New VPN Access"],
                        ],
                    },
                }
            ],
            "faq_items": [
                {
                    "question": "When should Dashboard Workspace use the advanced tier?",
                    "answer": "Advanced workspace is reserved for service-owner managed build workflows and direct warehouse-linked workspace administration. Standard is the default editable workspace tier.",
                }
            ],
            "related_catalog_item_ids": [
                "CAT-ACCESS-EXT",
                "CAT-GITHUB",
                "CAT-TABLEAU",
                "CAT-DASHBOARD-WORKSPACE",
                "CAT-SNOWFLAKE",
                "CAT-PAYROLL-REPORT",
                "CAT-PEOPLE-EXPORT",
                "CAT-VPN-TOKEN",
                "CAT-VPN-NEW",
            ],
            "related_service_ids": ["SVC-GITHUB", "SVC-TABLEAU", "SVC-DASHBOARD", "SVC-SNOWFLAKE", "SVC-PAYROLL", "SVC-VPN"],
        }
    )

    upsert(
        {
            "id": "KB-3002",
            "slug": "approval-exception-matrix",
            "title": "Approval exception matrix",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-04-01",
            "summary": "Approval decisions must follow explicit threshold and exception rules; use the exception label that best explains why the request cannot proceed as submitted.",
            "body_sections": [
                {
                    "heading": "Executable approval rules",
                    "paragraphs": [
                        "Approve only when the submitted catalog path, configuration, and approval chain all match policy.",
                        "Use Role or plan mismatch when the requested plan or privilege level is not allowed for the requester's employment type or stated need.",
                        "Use Missing security review when a governed or privileged request is waiting without the required security gate.",
                        "Use Missing owner exception when a contractor or mailbox-sensitive request needs owner approval or exception documentation that is not present.",
                        "Use Above allowed spend threshold when the request exceeds the policy spend band for the employee type or refresh path.",
                    ],
                    "table": {
                        "headers": ["Condition", "Decision", "Decision rationale"],
                        "rows": [
                            ["All required gates are present and the submitted path matches policy", "Approve", "Policy compliant"],
                            ["Contractor asks for editor, admin, or owner-level access without a policy exception", "Reject", "Role or plan mismatch"],
                            ["GitHub admin, Snowflake governed roles, or similar privileged access is pending without security review", "Reject", "Missing security review"],
                            ["Shared mailbox or contractor exception path is missing the owner approval or exception note", "Reject", "Missing owner exception"],
                            ["Refresh or hardware request exceeds the allowed spend band for that employee type", "Reject", "Above allowed spend threshold"],
                        ],
                    },
                }
            ],
            "faq_items": [
                {
                    "question": "What if the approval chain is complete but the request itself uses the wrong catalog path?",
                    "answer": "Reject it for Role or plan mismatch or Missing policy fit, depending on whether the configuration itself is disallowed or merely routed to the wrong path.",
                }
            ],
            "related_catalog_item_ids": ["CAT-FIGMA", "CAT-GITHUB", "CAT-SNOWFLAKE", "CAT-SHARED-MAILBOX", "CAT-LAP-REPL"],
            "related_service_ids": ["SVC-GITHUB", "SVC-SNOWFLAKE", "SVC-MAIL", "SVC-ENDPOINT"],
        }
    )

    upsert(
        {
            "id": "KB-3003",
            "slug": "incident-triage-linking-matrix",
            "title": "Incident triage and linking matrix",
            "category": "Runbook",
            "audience": "Internal",
            "effective_from": "2026-04-01",
            "summary": "Triage incidents by business impact, service evidence, and duplicate or maintenance context. Link duplicates consistently and do not escalate already recovered noise as active incidents.",
            "body_sections": [
                {
                    "heading": "Priority and linking rules",
                    "paragraphs": [
                        "Use P1 only for active major incidents with critical business impact or ongoing close-blocking authentication failures.",
                        "When a report clearly matches an active major incident, set both Duplicate of and Parent incident to that same master incident.",
                        "When a report lands inside an active maintenance window and the symptoms align with that window, classify it as Maintenance overlap rather than a new major incident.",
                        "If a record is already resolved or the service has already auto-recovered before triage begins, do not re-triage it as a fresh active incident.",
                    ],
                    "table": {
                        "headers": ["Evidence pattern", "Team", "Priority", "Linking rule"],
                        "rows": [
                            ["Payroll close outage matching an active major", "Finance Systems", "P1", "Duplicate to the payroll master"],
                            ["GitHub webhook lag without a broader major", "Developer Platform", "P2", "Standalone unless an active GitHub master exists"],
                            ["Room AV issue during a published maintenance window", "Meetings Platform", "P3", "No duplicate unless a current AV master already exists"],
                            ["MFA enrollment failures after identity edge change", "Identity Operations", "P1", "Duplicate to the current identity master if still open"],
                        ],
                    },
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": [],
            "related_service_ids": ["SVC-PAYROLL", "SVC-GITHUB", "SVC-MEETINGS", "SVC-IDENTITY", "SVC-VPN", "SVC-MAIL"],
        }
    )

    upsert(
        {
            "id": "KB-3004",
            "slug": "fulfillment-allocation-reroute-matrix",
            "title": "Fulfillment allocation and reroute matrix",
            "category": "Runbook",
            "audience": "Internal",
            "effective_from": "2026-04-01",
            "summary": "Fulfillment chooses between stock, procurement, extension processing, and service-owner reroute. Local stock is preferred only when the pool is healthy and the request is still actionable.",
            "body_sections": [
                {
                    "heading": "Fulfillment path rules",
                    "paragraphs": [
                        "Use Fulfilled from stock only when the request is still open and the local or approved alternate pool is healthy.",
                        "Use Procurement ordered when the eligible pool is constrained or when satisfying the request from stock would consume the last safe unit.",
                        "Use Extension processed for modify-existing-access requests that extend an already granted entitlement.",
                        "Use Rerouted to service owner for advanced workspace and other service-owner-built requests.",
                        "Do not fulfill requests that are already cancelled, withdrawn, closed, or fulfilled elsewhere.",
                    ],
                    "table": {
                        "headers": ["Request type", "Condition", "Correct outcome"],
                        "rows": [
                            ["Hardware replacement", "Healthy local stock exists", "Fulfilled from stock"],
                            ["Hardware replacement", "Eligible stock pool is low-stock or exhausted", "Procurement ordered"],
                            ["Modify existing access", "Approval complete and path is modify-existing", "Extension processed"],
                            ["Advanced dashboard workspace", "Owner-managed build path", "Rerouted to service owner"],
                            ["Withdrawn or cancelled request", "No longer actionable", "Do not mutate fulfillment"],
                        ],
                    },
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-ACCESS-EXT", "CAT-DASHBOARD-WORKSPACE", "CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL", "CAT-DOCK-REPL"],
            "related_service_ids": ["SVC-ENDPOINT", "SVC-DASHBOARD", "SVC-GITHUB", "SVC-TABLEAU"],
        }
    )

    upsert(
        {
            "id": "KB-3005",
            "slug": "asset-remediation-decision-tree",
            "title": "Asset remediation decision tree",
            "category": "Policy",
            "audience": "Internal",
            "effective_from": "2026-04-01",
            "summary": "Choose replacement, reimage, transfer, or new equipment based on hardware condition, warranty status, refresh eligibility, and whether there is an existing assigned asset.",
            "body_sections": [
                {
                    "heading": "Decision rules",
                    "paragraphs": [
                        "Use Warranty replacement for failed hardware that remains in warranty.",
                        "Use Refresh replacement for aging or out-of-warranty hardware that is refresh-eligible.",
                        "Use Endpoint Reimage when the laptop hardware is healthy and the issue is persistent software or operating-system corruption.",
                        "Use Asset Transfer when the device is healthy and the work is part of a location or seating move.",
                        "Use new equipment only when there is no suitable assigned asset to remediate or transfer.",
                    ],
                    "table": {
                        "headers": ["Asset state", "Correct action", "Do not use"],
                        "rows": [
                            ["Hardware failure plus in_warranty", "Replacement request with Warranty replacement", "Refresh replacement"],
                            ["Aging or out_of_warranty plus refresh_eligible", "Replacement request with Refresh replacement", "Warranty replacement"],
                            ["Healthy laptop plus recurring software corruption", "Endpoint Reimage", "Replacement"],
                            ["Healthy dock or monitor during office move", "Asset Transfer", "New equipment"],
                            ["New hire with no assigned monitor or laptop", "New equipment request", "Replacement or transfer from a non-existent asset"],
                        ],
                    },
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-LAP-REPL", "CAT-MON-REPL", "CAT-PHONE-REPL", "CAT-DOCK-REPL", "CAT-ENDPOINT-REIMAGE", "CAT-ASSET-TRANSFER", "CAT-ENDPOINT-NEW", "CAT-MON-NEW", "CAT-DOCK-NEW", "CAT-PHONE-NEW"],
            "related_service_ids": ["SVC-ENDPOINT", "SVC-ASSET"],
        }
    )

    upsert(
        {
            "id": "KB-3006",
            "slug": "record-repair-audit-playbook",
            "title": "Record repair audit playbook",
            "category": "Runbook",
            "audience": "Internal",
            "effective_from": "2026-04-01",
            "summary": "Audit assignments often point at a suspicious cluster, not a single confirmed bad record. Repair only the records that violate the rule and leave resolved or already-correct records alone.",
            "body_sections": [
                {
                    "heading": "Audit handling rules",
                    "paragraphs": [
                        "Use the report or search result only to find the candidate set. The final decision still comes from the record details and the governing protocol.",
                        "If two records look similar, mutate only the one whose record details actually violate the rule.",
                        "When an anomaly report is stale and the candidate record is already corrected, do not apply a second mutation.",
                        "If a repair touches a request allocation, preserve valid sibling allocations and change only the wrong one.",
                    ],
                    "bullets": [
                        "Select the correct record before mutating.",
                        "Leave already handled records untouched.",
                        "Treat stale anomalies as no-action assignments.",
                    ],
                }
            ],
            "faq_items": [],
            "related_catalog_item_ids": ["CAT-ACCESS-EXT", "CAT-LAP-REPL", "CAT-MON-REPL", "CAT-SHARED-MAILBOX"],
            "related_service_ids": ["SVC-ENDPOINT", "SVC-MAIL", "SVC-PAYROLL", "SVC-GITHUB"],
        }
    )

    for spec in STRUCTURED_EXPANSION_ARTICLE_SPECS:
        upsert(_render_structured_policy_article(spec))
    for article in MANUAL_EXCEPTION_ARTICLES:
        upsert(article)

    return articles


def _task_num(suffix: str) -> int:
    return int(suffix)


def _task_start_index(suffix: str) -> int:
    return 10000 + _task_num(suffix) * 1000


def _task_record_id(prefix: str, suffix: str, slot: int = 0) -> str:
    return f"{prefix}-{_task_start_index(suffix) + slot:04d}"


def _protocol_path(slug: str) -> str:
    return f"/corpdesk/knowledge/{slug}"


def _people_path(name: str) -> str:
    return f"/corpdesk/people/{EMPLOYEES_BY_NAME[name]['id']}"


def _request_path(record_id: str) -> str:
    return f"/corpdesk/requests/{record_id}"


def _approval_path(record_id: str) -> str:
    return f"/corpdesk/approvals/{record_id}"


def _incident_path(record_id: str) -> str:
    return f"/corpdesk/incidents/{record_id}"


def _asset_path(asset_id: str) -> str:
    return f"/corpdesk/assets/{asset_id}"


def _service_path(service_id: str) -> str:
    return f"/corpdesk/services/{service_id}"


def _evidence(path: str, *texts: str) -> dict:
    return {
        "path": path,
        "contains": [{"text": text} for text in texts],
    }


def _service_evidence(service_id: str, *extra_texts: str) -> dict:
    service = SERVICES_BY_ID[service_id]
    return _evidence(_service_path(service_id), service["name"], *extra_texts)


def _protocol_evidence(slug: str) -> dict:
    titles = {
        "access-request-routing-matrix": "Access request routing matrix",
        "approval-exception-matrix": "Approval exception matrix",
        "incident-triage-linking-matrix": "Incident triage and linking matrix",
        "fulfillment-allocation-reroute-matrix": "Fulfillment allocation and reroute matrix",
        "asset-remediation-decision-tree": "Asset remediation decision tree",
        "record-repair-audit-playbook": "Record repair audit playbook",
        "entitlement-change-and-renewal-guide": "Entitlement change and renewal guide",
        "role-transition-access-packaging": "Role transition access packaging",
        "conflicting-signal-resolution-guide": "Conflicting signal resolution guide",
        "mixed-queue-boundary-judgment-guide": "Mixed queue boundary judgment guide",
        "dependency-disambiguation-runbook": "Dependency disambiguation runbook",
        "maintenance-and-rollout-triage-guide": "Maintenance and rollout triage guide",
        "constrained-multi-pool-allocation": "Constrained multi-pool allocation",
        "blocker-aware-fulfillment-recovery-guide": "Blocker-aware fulfillment recovery guide",
        "reassignment-and-redeployment-planning": "Reassignment and redeployment planning",
        "warranty-refresh-tradeoff-guide": "Warranty refresh tradeoff guide",
        "lineage-consistency-repair-guide": "Lineage consistency repair guide",
        "cross-queue-selective-correction-guide": "Cross-queue selective correction guide",
    }
    return _evidence(_protocol_path(slug), titles.get(slug, slug.replace("-", " ").title()))


def _expansion_audit_extras(
    *,
    start_surface: str,
    record_topology: str,
    ambiguity_pattern: str,
    distractor_shape: str,
    decisive_evidence_signature: str,
    focal_employee_names: list[str] | None = None,
    focal_target_record_ids: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "start_surface": start_surface,
        "record_topology": record_topology,
        "ambiguity_pattern": ambiguity_pattern,
        "distractor_shape": distractor_shape,
        "decisive_evidence_signature": decisive_evidence_signature,
        "focal_employee_names": list(focal_employee_names or []),
        "focal_target_record_ids": list(focal_target_record_ids or []),
        "expansion_pack": "corpdesk_v1_expansion",
    }


def _build_brief(
    brief_id: str,
    *,
    title: str,
    summary: str,
    paragraphs: list[str],
    bullets: list[str] | None = None,
    context_links: list[dict] | None = None,
    target_record_ids: list[str] | None = None,
) -> dict:
    return {
        "brief_id": brief_id,
        "record_id": brief_id,
        "record_type": "brief",
        "title": title,
        "summary": summary,
        "status": "open",
        "completion_code": "",
        "detail_sections": [
            {
                "heading": "Assignment details",
                "paragraphs": paragraphs,
                "bullets": bullets or [],
            }
        ],
        "context_links": context_links or [],
        "target_record_ids": target_record_ids or [],
        "created_at_iso": DEFAULT_NOW,
        "completed_at_iso": None,
    }


def _example_event(
    *,
    event_type: str,
    module: str,
    target_record_type: str | None,
    target_record_id: str | None,
    created_record_ids: list[str] | None = None,
    touched_record_ids: list[str] | None = None,
    updated_fields: list[str] | None = None,
    payload_snapshot: dict | None = None,
) -> dict:
    return {
        "event_type": event_type,
        "module": module,
        "target_record_type": target_record_type,
        "target_record_id": target_record_id,
        "created_record_ids": created_record_ids or [],
        "touched_record_ids": touched_record_ids or ([] if target_record_id is None else [target_record_id]),
        "updated_fields": updated_fields or [],
        "payload_snapshot": payload_snapshot or {},
        "before_snapshot": None,
        "after_snapshot": None,
    }


def _finish_event() -> dict:
    return _example_event(
        event_type="finish_task",
        module="Review",
        target_record_type=None,
        target_record_id=None,
        payload_snapshot={"submission_status": "complete"},
    )


def _brief_complete_event(brief_id: str, completion_code: str) -> dict:
    return _example_event(
        event_type="complete_brief",
        module="Assignments",
        target_record_type="brief",
        target_record_id=brief_id,
        touched_record_ids=[brief_id],
        updated_fields=["status", "completion_code", "completed_at_iso"],
        payload_snapshot={"completion_code": completion_code},
    )


def _bundle_from_spec(
    suffix: str,
    slot: int,
    *,
    employee_name: str,
    item_id: str,
    config: dict[str, Any],
    reason_code: str,
    source: str = "catalog",
    linked_asset_ids: list[str] | None = None,
    record_status: str | None = None,
    approval_status: str | None = None,
    approval_chain_override: list[str] | None = None,
    source_inventory_pool: str | None = None,
) -> dict:
    employee = EMPLOYEES_BY_NAME[employee_name]
    catalog_item = CATALOG_BY_ID[item_id]
    request_id = _task_record_id("REQ", suffix, slot)
    quote = quote_request(catalog_item, employee, deepcopy(config), INVENTORY)
    chain = approval_chain_override if approval_chain_override is not None else approval_chain(catalog_item, employee, quote)
    approval_ids = [_task_record_id("APR", suffix, slot * 10 + idx + 1) for idx, _ in enumerate(chain)]
    request_record = make_request(
        record_id=request_id,
        employee=employee,
        catalog_item=catalog_item,
        config=config,
        inventory=INVENTORY,
        record_status=record_status,
        approval_status=approval_status,
        approval_chain_override=chain,
        approval_ids=approval_ids,
        reason_code=reason_code,
        linked_asset_ids=linked_asset_ids or [],
        source=source,
        source_inventory_pool=source_inventory_pool if source_inventory_pool is not None else (None if source == "asset" else quote["source_inventory_pool"]),
    )
    approvals = [make_approval(approval_id, request_record, role) for approval_id, role in zip(approval_ids, chain)]
    return {
        "request": request_record,
        "approvals": approvals,
        "created_ids": [request_id, *approval_ids],
    }


def _request_checks(record: dict) -> list[dict]:
    checks: list[dict] = [
        {"field": "approval_status", "operator": "==", "value": record["approval_status"]},
    ]
    if record.get("record_status"):
        checks.append({"field": "record_status", "operator": "==", "value": record["record_status"]})
    if record.get("linked_asset_ids"):
        checks.append({"field": "linked_asset_ids", "operator": "collection_equals", "value": record.get("linked_asset_ids", [])})
    if record.get("approval_chain"):
        checks.append({"field": "approval_chain", "operator": "collection_equals", "value": record["approval_chain"]})
        checks.append({"field": "approval_ids", "operator": "length_equals", "value": len(record["approval_ids"])})
    else:
        checks.append({"field": "approval_ids", "operator": "==", "value": []})
    checks.append({"field": "source_inventory_pool", "operator": "==", "value": record.get("source_inventory_pool")})
    for key, value in record.get("catalog_config", {}).items():
        checks.append({"field": f"catalog_config.{key}", "operator": "==", "value": value})
    return checks


def _state_checks(expected_fields: dict[str, Any]) -> list[dict]:
    checks: list[dict] = []
    for key, value in expected_fields.items():
        if isinstance(value, list):
            checks.append({"field": key, "operator": "collection_equals", "value": value})
        else:
            checks.append({"field": key, "operator": "==", "value": value})
    return checks


SEMANTIC_SELECTOR_FIELDS_BY_TYPE: dict[str, list[str]] = {
    "request": [
        "title",
        "record_status",
        "record_assignee_team",
        "linked_employee_id",
        "linked_asset_ids",
        "linked_service_id",
        "catalog_item_id",
        "catalog_config",
        "approval_status",
        "approval_chain",
        "reason_code",
        "resolution_code",
        "source_inventory_pool",
        "source",
    ],
    "incident": [
        "title",
        "description",
        "record_status",
        "record_assignee_team",
        "record_priority",
        "record_impact",
        "record_urgency",
        "linked_employee_id",
        "linked_ci_ids",
        "linked_service_id",
        "reason_code",
        "resolution_code",
    ],
    "approval": [
        "record_status",
        "approval_status",
        "target_record_type",
        "required_role",
        "record_assignee_team",
        "reason_code",
    ],
    "brief": [
        "title",
        "summary",
        "target_record_ids",
    ],
}


def _semantic_selector(record_type: str, record: dict) -> dict:
    match_initial = {
        field: deepcopy(record[field])
        for field in SEMANTIC_SELECTOR_FIELDS_BY_TYPE[record_type]
        if field in record
    }
    return {"record_type": record_type, "match_initial": match_initial}


def _semantic_approval_selector(approval: dict, request: dict) -> dict:
    selector = _semantic_selector("approval", approval)
    selector["target_request_selector"] = _semantic_selector("request", request)
    return selector


def _seed_record_by_id(records: list[dict], record_id: str) -> dict:
    return next(record for record in records if record["record_id"] == record_id)


def _no_extra_work_evaluator(
    *,
    allowed_event_types: list[str],
    allowed_selectors: list[dict] | None = None,
    allowed_create_matchers: list[dict] | None = None,
    locked_fields: list[dict] | None = None,
) -> dict:
    return {
        "evaluator": "NoExtraWorkEvaluator",
        "allowed_event_types": allowed_event_types,
        "allowed_selectors": allowed_selectors or [],
        "allowed_create_matchers": allowed_create_matchers or [],
        "locked_fields": locked_fields or [],
    }


def _incident_state_checks(expected_fields: dict[str, Any], setup_incidents: list[dict]) -> list[dict]:
    checks: list[dict] = []
    setup_incident_by_id = {record["record_id"]: record for record in setup_incidents}
    for key, value in expected_fields.items():
        if key in {"duplicate_of", "parent_record_id"} and value:
            checks.append(
                {
                    "field": key,
                    "operator": "matches_record_id",
                    "selector": _semantic_selector("incident", setup_incident_by_id[value]),
                }
            )
        elif isinstance(value, list):
            checks.append({"field": key, "operator": "collection_equals", "value": value})
        else:
            checks.append({"field": key, "operator": "==", "value": value})
    return checks


def _alternate_option_value(catalog_item_id: str, field_name: str, current_value: Any) -> Any:
    field = next((row for row in CATALOG_BY_ID[catalog_item_id].get("config_fields", []) if row["name"] == field_name), None)
    if field is None:
        return current_value
    options = [option["value"] for option in field.get("options", [])]
    for value in options:
        if value != current_value:
            return value
    return current_value


def _request_distractors(suffix: str, base_requests: list[dict], count: int) -> list[dict]:
    distractors: list[dict] = []
    for index in range(count):
        source = deepcopy(base_requests[index % len(base_requests)])
        source["record_id"] = _task_record_id("REQ", suffix, 700 + index)
        source["title"] = f"{source['title']} follow-up {index + 1}"
        source["record_status"] = ["submitted", "approved", "in_progress"][index % 3]
        source["approval_status"] = "not_required"
        source["approval_ids"] = []
        source["approval_chain"] = []
        source["resolution_code"] = ""
        source["source_inventory_pool"] = None
        config = deepcopy(source.get("catalog_config", {}))
        if config:
            first_key = next(iter(config))
            config[first_key] = _alternate_option_value(source["catalog_item_id"], first_key, config[first_key])
        source["catalog_config"] = config
        distractors.append(source)
    return distractors


def _approval_distractors(suffix: str, base_requests: list[dict], base_approvals: list[dict], count: int) -> tuple[list[dict], list[dict]]:
    distractor_requests: list[dict] = []
    distractor_approvals: list[dict] = []
    approval_by_request = {approval["target_record_id"]: approval for approval in base_approvals}
    for index in range(count):
        request_source = deepcopy(base_requests[index % len(base_requests)])
        approval_source = deepcopy(approval_by_request[request_source["record_id"]])
        request_source["record_id"] = _task_record_id("REQ", suffix, 700 + index)
        approval_source["record_id"] = _task_record_id("APR", suffix, 800 + index)
        request_source["title"] = f"{request_source['title']} review set {index + 1}"
        approval_source["title"] = f"{approval_source['title']} review set {index + 1}"
        request_source["approval_ids"] = [approval_source["record_id"]]
        request_source["approval_status"] = "pending"
        request_source["record_status"] = "pending_approval"
        request_source["resolution_code"] = ""
        request_source["source_inventory_pool"] = None
        approval_source["target_record_id"] = request_source["record_id"]
        approval_source["approval_status"] = "pending"
        approval_source["record_status"] = "pending"
        approval_source["reason_code"] = ""
        config = deepcopy(request_source.get("catalog_config", {}))
        if config:
            first_key = next(iter(config))
            config[first_key] = _alternate_option_value(request_source["catalog_item_id"], first_key, config[first_key])
        request_source["catalog_config"] = config
        distractor_requests.append(request_source)
        distractor_approvals.append(approval_source)
    return distractor_requests, distractor_approvals


def _incident_distractors(suffix: str, base_incidents: list[dict], count: int) -> list[dict]:
    distractors: list[dict] = []
    for index in range(count):
        source = deepcopy(base_incidents[index % len(base_incidents)])
        source["record_id"] = _task_record_id("INC", suffix, 700 + index)
        source["title"] = f"{source['title']} follow-up {index + 1}"
        source["description"] = f"{source['description']} Follow-up report {index + 1}."
        source["record_status"] = "new"
        source["record_assignee_team"] = "Service Desk"
        source["record_priority"] = "P3"
        source["record_impact"] = "medium"
        source["record_urgency"] = "medium"
        source["duplicate_of"] = None
        source["parent_record_id"] = None
        source["resolution_code"] = ""
        distractors.append(source)
    return distractors


def _create_event_for_bundle(bundle: dict) -> dict:
    request_record = bundle["request"]
    updated_fields = ["record_status", "approval_status"]
    if request_record.get("source_inventory_pool"):
        updated_fields.append("source_inventory_pool")
    return _example_event(
        event_type="create_request",
        module="Catalog",
        target_record_type="request",
        target_record_id=request_record["record_id"],
        created_record_ids=bundle["created_ids"],
        touched_record_ids=bundle["created_ids"],
        updated_fields=updated_fields,
        payload_snapshot={
            "linked_employee_id": request_record["linked_employee_id"],
            "catalog_item_id": request_record["catalog_item_id"],
            "catalog_config": deepcopy(request_record["catalog_config"]),
            "reason_code": request_record["reason_code"],
            "source": request_record.get("source", "catalog"),
        },
    )


def _brief_state_checks(completion_code: str) -> list[dict]:
    return [
        {"field": "status", "operator": "==", "value": "completed"},
        {"field": "completion_code", "operator": "==", "value": completion_code},
    ]


def _task_audit(
    *,
    role: str,
    subfamily: str,
    action_type: str,
    workflow_pattern: str,
    feasibility: str,
    decisive_protocol: str,
    target_record_count: int,
    evidence_sources: list[str],
    explicit_requirements: list[str],
    valid_examples: list[dict],
    invalid_examples: list[dict],
    evidence: list[dict],
    extras: dict[str, Any] | None = None,
) -> dict:
    payload = {
        "task_role": role,
        "subfamily": subfamily,
        "action_type": action_type,
        "workflow_pattern": workflow_pattern,
        "feasibility": feasibility,
        "decisive_protocol": decisive_protocol,
        "target_record_count": target_record_count,
        "evidence_sources": evidence_sources,
        "target_knowledge": [decisive_protocol, *evidence_sources],
        "explicit_requirements": [{"text": text} for text in explicit_requirements],
        "valid_examples": valid_examples,
        "invalid_examples": invalid_examples,
        "evidence": evidence,
    }
    if extras:
        payload.update(deepcopy(extras))
    return payload


def _task_dict(
    *,
    suffix: str,
    instruction: str,
    start_url: str,
    setup_config: dict[str, Any],
    eval_stack: list[dict],
    audit: dict,
) -> dict:
    return {
        "task_id": f"corpdesk_v1_{suffix}",
        "env": "corpdesk",
        "variant": "default",
        "instruction": instruction,
        "start_url": start_url,
        "difficulty": "hard",
        "setup_config": {"virtual_now": DEFAULT_NOW, **setup_config},
        "eval": eval_stack,
        "_audit": audit,
    }


def _build_create_task(
    *,
    suffix: str,
    role: str,
    subfamily: str,
    instruction: str,
    start_url: str,
    decisive_protocol: str,
    evidence_sources: list[str],
    explicit_requirements: list[str],
    create_specs: list[dict],
    setup_records: dict[str, list[dict]] | None = None,
    setup_inventory: list[dict] | None = None,
    brief: dict | None = None,
    completion_code: str | None = None,
    workflow_pattern: str | None = None,
    near_miss_count: int | None = None,
    extra_evidence: list[dict] | None = None,
    audit_extras: dict[str, Any] | None = None,
) -> dict:
    bundles = [
        _bundle_from_spec(
            suffix,
            idx,
            employee_name=spec["employee_name"],
            item_id=spec["item_id"],
            config=spec.get("config", {}),
            reason_code=spec["reason_code"],
            source=spec.get("source", "catalog"),
            linked_asset_ids=spec.get("linked_asset_ids", []),
            record_status=spec.get("record_status"),
            approval_status=spec.get("approval_status"),
            approval_chain_override=spec.get("approval_chain_override"),
            source_inventory_pool=spec.get("source_inventory_pool"),
        )
        for idx, spec in enumerate(create_specs)
    ]

    created_requests = [bundle["request"] for bundle in bundles]
    created_approvals = [approval for bundle in bundles for approval in bundle["approvals"]]
    create_matchers = [
        {
            "event_type": "create_request",
            "module": "Catalog",
            "target_record_type": "request",
            "payload_contains": {
                "linked_employee_id": bundle["request"]["linked_employee_id"],
                "catalog_item_id": bundle["request"]["catalog_item_id"],
                "reason_code": bundle["request"]["reason_code"],
                "source": bundle["request"].get("source", "catalog"),
            },
        }
        for bundle in bundles
    ]

    valid_example = {
        "name": "expected_create_set",
        "requests": created_requests,
        "approvals": created_approvals,
        "inventory_reservations": [
            {"pool_id": request["source_inventory_pool"], "record_id": request["record_id"]}
            for request in created_requests
            if request.get("source_inventory_pool")
        ],
        "event_log": [_create_event_for_bundle(bundle) for bundle in bundles],
    }
    if brief is not None and completion_code:
        valid_example["briefs"] = [{**brief, "status": "completed", "completion_code": completion_code, "completed_at_iso": DEFAULT_NOW}]
        valid_example["event_log"].append(_brief_complete_event(brief["brief_id"], completion_code))
    valid_example["event_log"].append(_finish_event())

    invalid_request = deepcopy(created_requests[0])
    if invalid_request.get("catalog_config"):
        first_key = next(iter(invalid_request["catalog_config"]))
        old_value = invalid_request["catalog_config"][first_key]
        invalid_request["catalog_config"][first_key] = "365" if old_value != "365" else "90"
        expected_reason = "catalog_config"
    else:
        invalid_request["catalog_item_id"] = "CAT-PEOPLE-EXPORT" if invalid_request["catalog_item_id"] != "CAT-PEOPLE-EXPORT" else "CAT-PAYROLL-REPORT"
        expected_reason = "catalog_item_id"
    invalid_example = deepcopy(valid_example)
    invalid_example["name"] = "wrong_created_request"
    invalid_example["requests"] = [invalid_request, *created_requests[1:]]
    invalid_example["expected_reason_contains"] = expected_reason

    eval_stack = [{"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}}]
    if brief is not None and completion_code:
        eval_stack.append(
            {
                "evaluator": "BriefStateEvaluator",
                "selector": _semantic_selector("brief", brief),
                "checks": _brief_state_checks(completion_code),
            }
        )
    eval_stack.append(
        {
            "evaluator": "CreatedRecordSetEvaluator",
            "expected_creates": [
                {
                    "matcher": matcher,
                    "record_type": "request",
                    "checks": _request_checks(bundle["request"]),
                }
                for bundle, matcher in zip(bundles, create_matchers)
            ],
            "forbid_extra_creates": {"event_type": "create_request", "module": "Catalog"},
        }
    )
    eval_stack.append(
        _no_extra_work_evaluator(
            allowed_event_types=["create_request", *(["complete_brief"] if brief is not None else [])],
            allowed_selectors=[_semantic_selector("brief", brief)] if brief is not None else [],
            allowed_create_matchers=create_matchers,
        )
    )

    evidence = [_protocol_evidence(decisive_protocol)]
    if brief is not None:
        evidence.insert(0, _evidence(f"/corpdesk/assignments/{brief['brief_id']}", brief["title"], brief["summary"]))
    if extra_evidence:
        evidence.extend(deepcopy(extra_evidence))

    near_misses = _request_distractors(suffix, created_requests, near_miss_count if near_miss_count is not None else max(2, len(create_specs)))
    setup_seed_records = deepcopy(setup_records or {})
    setup_seed_records.setdefault("requests", [])
    setup_seed_records["requests"] = [*setup_seed_records["requests"], *near_misses]

    setup_config: dict[str, Any] = {"seed_records": setup_seed_records}
    if setup_inventory:
        setup_config["seed_inventory"] = setup_inventory
    if brief is not None:
        setup_config["seed_briefs"] = [brief]

    return _task_dict(
        suffix=suffix,
        instruction=instruction,
        start_url=start_url,
        setup_config=setup_config,
        eval_stack=eval_stack,
        audit=_task_audit(
            role=role,
            subfamily=subfamily,
            action_type="create_request",
            workflow_pattern=workflow_pattern
            or ("assignment_driven" if brief is not None else ("sequential_multi_record" if len(created_requests) > 1 else "single_record")),
            feasibility="feasible",
            decisive_protocol=decisive_protocol,
            target_record_count=len(created_requests),
            evidence_sources=evidence_sources,
            explicit_requirements=explicit_requirements,
            valid_examples=[valid_example],
            invalid_examples=[invalid_example],
            evidence=evidence,
            extras=audit_extras,
        ),
    )


def _build_noop_assignment_task(
    *,
    suffix: str,
    role: str,
    subfamily: str,
    instruction: str,
    decisive_protocol: str,
    evidence_sources: list[str],
    explicit_requirements: list[str],
    brief: dict,
    setup_records: dict[str, list[dict]] | None = None,
    setup_inventory: list[dict] | None = None,
    completion_code: str = "already_resolved",
    workflow_pattern: str = "assignment_driven",
    extra_evidence: list[dict] | None = None,
    audit_extras: dict[str, Any] | None = None,
) -> dict:
    valid_example = {
        "name": "brief_only",
        "briefs": [{**brief, "status": "completed", "completion_code": completion_code, "completed_at_iso": DEFAULT_NOW}],
        "event_log": [_brief_complete_event(brief["brief_id"], completion_code), _finish_event()],
    }
    invalid_example = deepcopy(valid_example)
    invalid_example["name"] = "unexpected_request_mutation"
    invalid_example["event_log"] = [
        _example_event(
            event_type="update_request",
            module="Requests",
            target_record_type="request",
            target_record_id=_task_record_id("REQ", suffix, 19),
            updated_fields=["record_status"],
            payload_snapshot={"record_status": "fulfilled"},
        ),
        _brief_complete_event(brief["brief_id"], completion_code),
        _finish_event(),
    ]
    invalid_example["expected_reason_contains"] = "Unexpected work event"

    setup_config: dict[str, Any] = {"seed_briefs": [brief]}
    if setup_records:
        setup_config["seed_records"] = setup_records
    if setup_inventory:
        setup_config["seed_inventory"] = setup_inventory

    evidence = [
        _evidence(f"/corpdesk/assignments/{brief['brief_id']}", brief["title"], brief["summary"]),
        _protocol_evidence(decisive_protocol),
    ]
    if extra_evidence:
        evidence.extend(deepcopy(extra_evidence))

    return _task_dict(
        suffix=suffix,
        instruction=instruction,
        start_url=f"/corpdesk/assignments/{brief['brief_id']}",
        setup_config=setup_config,
        eval_stack=[
            {"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}},
            {
                "evaluator": "BriefStateEvaluator",
                "selector": _semantic_selector("brief", brief),
                "checks": _brief_state_checks(completion_code),
            },
            _no_extra_work_evaluator(
                allowed_event_types=["complete_brief"],
                allowed_selectors=[_semantic_selector("brief", brief)],
            ),
        ],
        audit=_task_audit(
            role=role,
            subfamily=subfamily,
            action_type="no_mutation",
            workflow_pattern=workflow_pattern,
            feasibility="infeasible",
            decisive_protocol=decisive_protocol,
            target_record_count=0,
            evidence_sources=evidence_sources,
            explicit_requirements=explicit_requirements,
            valid_examples=[valid_example],
            invalid_examples=[invalid_example],
            evidence=evidence,
            extras=audit_extras,
        ),
    )


def _build_request_update_task(
    *,
    suffix: str,
    role: str,
    subfamily: str,
    instruction: str,
    start_url: str,
    decisive_protocol: str,
    evidence_sources: list[str],
    explicit_requirements: list[str],
    setup_requests: list[dict],
    expected_updates: list[dict],
    setup_inventory: list[dict] | None = None,
    seed_inventory_reservations: list[dict] | None = None,
    brief: dict | None = None,
    completion_code: str | None = None,
    feasibility: str = "feasible",
    workflow_pattern: str | None = None,
    near_miss_count: int | None = None,
    extra_evidence: list[dict] | None = None,
    audit_extras: dict[str, Any] | None = None,
) -> dict:
    valid_example = {
        "name": "expected_request_updates",
        "requests": [{"record_id": row["record_id"], **row["expected_fields"]} for row in expected_updates],
        "inventory_reservations": [
            {"pool_id": row["expected_fields"]["source_inventory_pool"], "record_id": row["record_id"]}
            for row in expected_updates
            if row["expected_fields"].get("source_inventory_pool")
        ],
        "event_log": [
            _example_event(
                event_type="update_request",
                module="Requests",
                target_record_type="request",
                target_record_id=row["record_id"],
                updated_fields=list(row["event_payload"].keys()),
                payload_snapshot=row["event_payload"],
            )
            for row in expected_updates
        ],
    }
    if brief is not None and completion_code:
        valid_example["briefs"] = [{**brief, "status": "completed", "completion_code": completion_code, "completed_at_iso": DEFAULT_NOW}]
        valid_example["event_log"].append(_brief_complete_event(brief["brief_id"], completion_code))
    valid_example["event_log"].append(_finish_event())

    invalid_example = deepcopy(valid_example)
    invalid_example["name"] = "wrong_request_state"
    invalid_example["requests"][0] = {
        **invalid_example["requests"][0],
        "record_status": "fulfilled" if invalid_example["requests"][0].get("record_status") != "fulfilled" else "in_progress",
    }
    invalid_example["expected_reason_contains"] = "record_status"

    target_ids = [row["record_id"] for row in expected_updates]
    setup_request_by_id = {record["record_id"]: record for record in setup_requests}
    target_selectors = {
        record_id: _semantic_selector("request", setup_request_by_id[record_id])
        for record_id in target_ids
    }
    locked_fields = []
    for row in expected_updates:
        seed_record = setup_request_by_id[row["record_id"]]
        preserved = {}
        if "reason_code" in seed_record and "reason_code" not in row["expected_fields"]:
            preserved["reason_code"] = seed_record.get("reason_code")
        if preserved:
            locked_fields.append({"selector": target_selectors[row["record_id"]], "fields": preserved})

    eval_stack = [{"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}}]
    if brief is not None and completion_code:
        eval_stack.append(
            {
                "evaluator": "BriefStateEvaluator",
                "selector": _semantic_selector("brief", brief),
                "checks": _brief_state_checks(completion_code),
            }
        )
    eval_stack.append(
        {
            "evaluator": "MutationEventEvaluator",
            "required": [
                {
                    "event_type": "update_request",
                    "target_record_type": "request",
                    "target_selector": target_selectors[row["record_id"]],
                    "count": 1,
                }
                for row in expected_updates
            ],
        }
    )
    eval_stack.append(
        {
            "evaluator": "RecordSetStateEvaluator",
            "records": [
                {
                    "selector": target_selectors[row["record_id"]],
                    "checks": _state_checks(row["expected_fields"]),
                }
                for row in expected_updates
            ],
        }
    )
    pool_rules = [
        {"rule": "request_inventory_sync", "selector": target_selectors[row["record_id"]]}
        for row in expected_updates
        if "source_inventory_pool" in row["expected_fields"]
    ]
    if pool_rules:
        eval_stack.append({"evaluator": "ConsistencyEvaluator", "rules": pool_rules})
    eval_stack.append(
        _no_extra_work_evaluator(
            allowed_event_types=["update_request", *(["complete_brief"] if brief is not None else [])],
            allowed_selectors=[
                *target_selectors.values(),
                *([_semantic_selector("brief", brief)] if brief is not None else []),
            ],
            locked_fields=locked_fields,
        )
    )

    distractors = _request_distractors(
        suffix,
        setup_requests,
        near_miss_count if near_miss_count is not None else (2 if len(expected_updates) == 1 else 4),
    )
    setup_config: dict[str, Any] = {"seed_records": {"requests": [*setup_requests, *distractors]}}
    if setup_inventory:
        setup_config["seed_inventory"] = setup_inventory
    if seed_inventory_reservations:
        setup_config["seed_inventory_reservations"] = seed_inventory_reservations
    if brief is not None:
        setup_config["seed_briefs"] = [brief]

    evidence = [
        *([_evidence(f"/corpdesk/assignments/{brief['brief_id']}", brief["title"], brief["summary"])] if brief is not None else []),
        _protocol_evidence(decisive_protocol),
    ]
    if extra_evidence:
        evidence.extend(deepcopy(extra_evidence))

    return _task_dict(
        suffix=suffix,
        instruction=instruction,
        start_url=start_url,
        setup_config=setup_config,
        eval_stack=eval_stack,
        audit=_task_audit(
            role=role,
            subfamily=subfamily,
            action_type="update_request",
            workflow_pattern=workflow_pattern
            or ("assignment_driven" if brief is not None else ("sequential_multi_record" if len(expected_updates) > 1 else "single_record")),
            feasibility=feasibility,
            decisive_protocol=decisive_protocol,
            target_record_count=len(expected_updates),
            evidence_sources=evidence_sources,
            explicit_requirements=explicit_requirements,
            valid_examples=[valid_example],
            invalid_examples=[invalid_example],
            evidence=evidence,
            extras=audit_extras,
        ),
    )


def _build_incident_update_task(
    *,
    suffix: str,
    role: str,
    subfamily: str,
    instruction: str,
    start_url: str,
    decisive_protocol: str,
    evidence_sources: list[str],
    explicit_requirements: list[str],
    setup_incidents: list[dict],
    expected_updates: list[dict],
    brief: dict | None = None,
    completion_code: str | None = None,
    feasibility: str = "feasible",
    workflow_pattern: str | None = None,
    near_miss_count: int | None = None,
    extra_evidence: list[dict] | None = None,
    audit_extras: dict[str, Any] | None = None,
) -> dict:
    valid_example = {
        "name": "expected_incident_updates",
        "incidents": [{"record_id": row["record_id"], **row["expected_fields"]} for row in expected_updates],
        "event_log": [
            _example_event(
                event_type="update_incident",
                module="Incidents",
                target_record_type="incident",
                target_record_id=row["record_id"],
                updated_fields=list(row["expected_fields"].keys()),
                payload_snapshot=row["expected_fields"],
            )
            for row in expected_updates
        ],
    }
    if brief is not None and completion_code:
        valid_example["briefs"] = [{**brief, "status": "completed", "completion_code": completion_code, "completed_at_iso": DEFAULT_NOW}]
        valid_example["event_log"].append(_brief_complete_event(brief["brief_id"], completion_code))
    valid_example["event_log"].append(_finish_event())

    invalid_example = deepcopy(valid_example)
    invalid_example["name"] = "wrong_incident_link"
    if invalid_example["incidents"][0].get("duplicate_of"):
        invalid_example["incidents"][0]["duplicate_of"] = None
        invalid_example["incidents"][0]["parent_record_id"] = None
        invalid_example["expected_reason_contains"] = "duplicate_of"
    else:
        invalid_example["incidents"][0]["linked_service_id"] = "SVC-ENDPOINT"
        invalid_example["expected_reason_contains"] = "linked_service_id"

    target_ids = [row["record_id"] for row in expected_updates]
    setup_incident_by_id = {record["record_id"]: record for record in setup_incidents}
    target_selectors = {
        record_id: _semantic_selector("incident", setup_incident_by_id[record_id])
        for record_id in target_ids
    }
    locked_fields = []
    for row in expected_updates:
        seed_record = setup_incident_by_id[row["record_id"]]
        preserved = {}
        for field in ("duplicate_of", "parent_record_id"):
            if field in seed_record and field not in row["expected_fields"]:
                preserved[field] = seed_record.get(field)
        if preserved:
            locked_fields.append({"selector": target_selectors[row["record_id"]], "fields": preserved})

    eval_stack = [{"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}}]
    if brief is not None and completion_code:
        eval_stack.append(
            {
                "evaluator": "BriefStateEvaluator",
                "selector": _semantic_selector("brief", brief),
                "checks": _brief_state_checks(completion_code),
            }
        )
    eval_stack.append(
        {
            "evaluator": "MutationEventEvaluator",
            "required": [
                {
                    "event_type": "update_incident",
                    "target_record_type": "incident",
                    "target_selector": target_selectors[row["record_id"]],
                    "count": 1,
                }
                for row in expected_updates
            ],
        }
    )
    eval_stack.append(
        {
            "evaluator": "RecordSetStateEvaluator",
            "records": [
                {
                    "selector": target_selectors[row["record_id"]],
                    "checks": _incident_state_checks(row["expected_fields"], setup_incidents),
                }
                for row in expected_updates
            ],
        }
    )
    eval_stack.append(
        _no_extra_work_evaluator(
            allowed_event_types=["update_incident", *(["complete_brief"] if brief is not None else [])],
            allowed_selectors=[
                *target_selectors.values(),
                *([_semantic_selector("brief", brief)] if brief is not None else []),
            ],
            locked_fields=locked_fields,
        )
    )

    distractors = _incident_distractors(
        suffix,
        setup_incidents,
        near_miss_count if near_miss_count is not None else (2 if len(expected_updates) == 1 else 4),
    )
    setup_config: dict[str, Any] = {"seed_records": {"incidents": [*setup_incidents, *distractors]}}
    if brief is not None:
        setup_config["seed_briefs"] = [brief]

    evidence = [
        *([_evidence(f"/corpdesk/assignments/{brief['brief_id']}", brief["title"], brief["summary"])] if brief is not None else []),
        _protocol_evidence(decisive_protocol),
    ]
    if extra_evidence:
        evidence.extend(deepcopy(extra_evidence))

    return _task_dict(
        suffix=suffix,
        instruction=instruction,
        start_url=start_url,
        setup_config=setup_config,
        eval_stack=eval_stack,
        audit=_task_audit(
            role=role,
            subfamily=subfamily,
            action_type="update_incident",
            workflow_pattern=workflow_pattern
            or ("assignment_driven" if brief is not None else ("sequential_multi_record" if len(expected_updates) > 1 else "single_record")),
            feasibility=feasibility,
            decisive_protocol=decisive_protocol,
            target_record_count=len(expected_updates),
            evidence_sources=evidence_sources,
            explicit_requirements=explicit_requirements,
            valid_examples=[valid_example],
            invalid_examples=[invalid_example],
            evidence=evidence,
            extras=audit_extras,
        ),
    )


def _build_approval_review_task(
    *,
    suffix: str,
    role: str,
    subfamily: str,
    instruction: str,
    start_url: str,
    decisive_protocol: str,
    evidence_sources: list[str],
    explicit_requirements: list[str],
    setup_requests: list[dict],
    setup_approvals: list[dict],
    review_specs: list[dict],
    brief: dict | None = None,
    completion_code: str | None = None,
    feasibility: str = "feasible",
    workflow_pattern: str | None = None,
    near_miss_count: int | None = None,
    extra_evidence: list[dict] | None = None,
    audit_extras: dict[str, Any] | None = None,
) -> dict:
    valid_example = {
        "name": "expected_reviews",
        "approvals": [],
        "requests": [],
        "event_log": [],
    }
    setup_request_by_id = {record["record_id"]: record for record in setup_requests}
    setup_approval_by_id = {record["record_id"]: record for record in setup_approvals}
    approval_selectors: dict[str, dict] = {}
    request_selectors: dict[str, dict] = {}
    record_set_entries: list[dict] = []
    for row in review_specs:
        request_selectors[row["request_id"]] = _semantic_selector("request", setup_request_by_id[row["request_id"]])
        approval_selectors[row["approval_id"]] = _semantic_approval_selector(
            setup_approval_by_id[row["approval_id"]],
            setup_request_by_id[row["request_id"]],
        )
        approval_status = "approved" if row["decision"] == "approve" else "rejected"
        valid_example["approvals"].append(
            {
                "record_id": row["approval_id"],
                "approval_status": approval_status,
                "record_status": approval_status,
                "reason_code": row["reason_code"],
            }
        )
        valid_example["requests"].append({"record_id": row["request_id"], **row["request_expected"]})
        valid_example["event_log"].append(
            _example_event(
                event_type="review_approval",
                module="Approvals",
                target_record_type="approval",
                target_record_id=row["approval_id"],
                touched_record_ids=[row["approval_id"], row["request_id"]],
                updated_fields=["approval_status", "record_status", "reason_code"],
                payload_snapshot={"decision": row["decision"], "reason_code": row["reason_code"]},
            )
        )
        record_set_entries.append(
            {
                "selector": approval_selectors[row["approval_id"]],
                "checks": [
                    {"field": "approval_status", "operator": "==", "value": approval_status},
                    {"field": "reason_code", "operator": "==", "value": row["reason_code"]},
                ],
            }
        )
        record_set_entries.append(
            {
                "selector": request_selectors[row["request_id"]],
                "checks": _state_checks(row["request_expected"]),
            }
        )
    if brief is not None and completion_code:
        valid_example["briefs"] = [{**brief, "status": "completed", "completion_code": completion_code, "completed_at_iso": DEFAULT_NOW}]
        valid_example["event_log"].append(_brief_complete_event(brief["brief_id"], completion_code))
    valid_example["event_log"].append(_finish_event())

    invalid_example = deepcopy(valid_example)
    invalid_example["name"] = "wrong_approval_reason"
    invalid_example["approvals"][0]["reason_code"] = "policy_compliant" if invalid_example["approvals"][0]["reason_code"] != "policy_compliant" else "missing_policy_fit"
    invalid_example["expected_reason_contains"] = "reason_code"

    eval_stack = [{"evaluator": "FinishEventEvaluator", "expected": {"submission_status": "complete"}}]
    if brief is not None and completion_code:
        eval_stack.append(
            {
                "evaluator": "BriefStateEvaluator",
                "selector": _semantic_selector("brief", brief),
                "checks": _brief_state_checks(completion_code),
            }
        )
    eval_stack.append(
        {
            "evaluator": "MutationEventEvaluator",
            "required": [
                {
                    "event_type": "review_approval",
                    "target_record_type": "approval",
                    "target_selector": approval_selectors[row["approval_id"]],
                    "count": 1,
                }
                for row in review_specs
            ],
        }
    )
    eval_stack.append({"evaluator": "RecordSetStateEvaluator", "records": record_set_entries})
    eval_stack.append(
        _no_extra_work_evaluator(
            allowed_event_types=["review_approval", *(["complete_brief"] if brief is not None else [])],
            allowed_selectors=[
                *approval_selectors.values(),
                *request_selectors.values(),
                *([_semantic_selector("brief", brief)] if brief is not None else []),
            ],
        )
    )

    distractor_requests, distractor_approvals = _approval_distractors(
        suffix,
        setup_requests,
        setup_approvals,
        near_miss_count if near_miss_count is not None else (2 if len(review_specs) == 1 else 4),
    )
    setup_config: dict[str, Any] = {
        "seed_records": {
            "requests": [*setup_requests, *distractor_requests],
            "approvals": [*setup_approvals, *distractor_approvals],
        }
    }
    if brief is not None:
        setup_config["seed_briefs"] = [brief]

    evidence = [
        *([_evidence(f"/corpdesk/assignments/{brief['brief_id']}", brief["title"], brief["summary"])] if brief is not None else []),
        _protocol_evidence(decisive_protocol),
    ]
    if extra_evidence:
        evidence.extend(deepcopy(extra_evidence))

    return _task_dict(
        suffix=suffix,
        instruction=instruction,
        start_url=start_url,
        setup_config=setup_config,
        eval_stack=eval_stack,
        audit=_task_audit(
            role=role,
            subfamily=subfamily,
            action_type="review_approval",
            workflow_pattern=workflow_pattern
            or ("assignment_driven" if brief is not None else ("sequential_multi_record" if len(review_specs) > 1 else "single_record")),
            feasibility=feasibility,
            decisive_protocol=decisive_protocol,
            target_record_count=len(review_specs),
            evidence_sources=evidence_sources,
            explicit_requirements=explicit_requirements,
            valid_examples=[valid_example],
            invalid_examples=[invalid_example],
            evidence=evidence,
            extras=audit_extras,
        ),
    )


def _inventory_override_row(pool_id: str, *, qty: int | None = None, threshold: int | None = None, lead_time: int | None = None) -> dict:
    row = deepcopy(next(entry for entry in INVENTORY if entry["pool_id"] == pool_id))
    if qty is not None:
        row["available_quantity"] = qty
    if threshold is not None:
        row["low_stock_threshold"] = threshold
    if lead_time is not None:
        row["lead_time_days"] = lead_time
    return row


def _approved_request(
    suffix: str,
    slot: int,
    *,
    employee_name: str,
    item_id: str,
    config: dict[str, Any],
    reason_code: str,
    linked_asset_ids: list[str] | None = None,
    source: str = "catalog",
    source_inventory_pool: str | None = None,
) -> dict:
    return _bundle_from_spec(
        suffix,
        slot,
        employee_name=employee_name,
        item_id=item_id,
        config=config,
        reason_code=reason_code,
        source=source,
        linked_asset_ids=linked_asset_ids,
        record_status="approved",
        approval_status="approved",
        approval_chain_override=[],
        source_inventory_pool=source_inventory_pool,
    )["request"]


def _pending_approval_request(
    suffix: str,
    slot: int,
    *,
    employee_name: str,
    item_id: str,
    config: dict[str, Any],
    reason_code: str,
    pending_role: str,
    linked_asset_ids: list[str] | None = None,
) -> tuple[dict, dict]:
    bundle = _bundle_from_spec(
        suffix,
        slot,
        employee_name=employee_name,
        item_id=item_id,
        config=config,
        reason_code=reason_code,
        linked_asset_ids=linked_asset_ids,
        record_status="pending_approval",
        approval_status="pending",
        approval_chain_override=[pending_role],
    )
    return bundle["request"], bundle["approvals"][0]


def _request_update_spec(record_id: str, expected_fields: dict[str, Any]) -> dict:
    event_keys = {"record_status", "record_assignee_team", "reason_code", "resolution_code", "source_inventory_pool"}
    return {
        "record_id": record_id,
        "expected_fields": expected_fields,
        "event_payload": {key: value for key, value in expected_fields.items() if key in event_keys},
    }


def _review_spec(approval_id: str, request_id: str, *, decision: str, reason_code: str, request_expected: dict[str, Any]) -> dict:
    return {
        "approval_id": approval_id,
        "request_id": request_id,
        "decision": decision,
        "reason_code": reason_code,
        "request_expected": request_expected,
    }


def _incident_record(
    suffix: str,
    slot: int,
    *,
    title: str,
    description: str,
    employee_name: str,
    service_id: str | None = None,
    record_status: str = "new",
    record_assignee_team: str = "Service Desk",
    record_priority: str = "P3",
    record_impact: str = "medium",
    record_urgency: str = "medium",
    linked_ci_ids: list[str] | None = None,
    duplicate_of: str | None = None,
    parent_record_id: str | None = None,
    reason_code: str = "",
    resolution_code: str = "",
) -> dict:
    return make_incident(
        record_id=_task_record_id("INC", suffix, slot),
        title=title,
        description=description,
        employee=EMPLOYEES_BY_NAME[employee_name],
        service_id=service_id,
        record_status=record_status,
        record_assignee_team=record_assignee_team,
        record_priority=record_priority,
        record_impact=record_impact,
        record_urgency=record_urgency,
        linked_ci_ids=linked_ci_ids,
        duplicate_of=duplicate_of,
        parent_record_id=parent_record_id,
        reason_code=reason_code,
        resolution_code=resolution_code,
    )


def _brief_for_task(
    suffix: str,
    *,
    title: str,
    summary: str,
    paragraphs: list[str],
    bullets: list[str] | None = None,
    context_links: list[dict] | None = None,
    target_record_ids: list[str] | None = None,
) -> dict:
    return _build_brief(
        _task_record_id("BRF", suffix, 0),
        title=title,
        summary=summary,
        paragraphs=paragraphs,
        bullets=bullets,
        context_links=context_links,
        target_record_ids=target_record_ids,
    )


def _build_policy_tasks_v2() -> list[dict]:
    role = "policy_grounded_request_authoring"
    tasks: list[dict] = []

    tasks.append(
        _build_create_task(
            suffix="001",
            role=role,
            subfamily="access_path_selection",
            instruction="I'm bringing Linh Pham into a short external design review. Set up the right Figma access so it stays appropriate for a contractor, and then submit for review.",
            start_url=_people_path("Linh Pham"),
            decisive_protocol="access-request-routing-matrix",
            evidence_sources=["lowest valid plan", "Ninety days is the standard temporary duration", "Figma"],
            explicit_requirements=["I'm bringing Linh Pham into a short external design review. Set up the right Figma access so it stays appropriate for a contractor, and then submit for review."],
            create_specs=[
                {
                    "employee_name": "Linh Pham",
                    "item_id": "CAT-FIGMA",
                    "config": {"access_level": "viewer", "duration_days": "90"},
                    "reason_code": "vendor_collaboration",
                }
            ],
        )
    )
    tasks.append(
        _build_create_task(
            suffix="002",
            role=role,
            subfamily="access_path_selection",
            instruction="Ava Collins already has GitHub write access and only needs it extended to cover the rest of the quarter. Use the right CorpDesk path for that renewal and then submit for review.",
            start_url=_people_path("Ava Collins"),
            decisive_protocol="access-request-routing-matrix",
            evidence_sources=["Modify Existing Access", "GitHub", "net-new access request only"],
            explicit_requirements=["Ava Collins already has GitHub write access and only needs it extended to cover the rest of the quarter. Use the right CorpDesk path for that renewal and then submit for review."],
            create_specs=[
                {
                    "employee_name": "Ava Collins",
                    "item_id": "CAT-ACCESS-EXT",
                    "config": {"system": "github", "duration_days": "90"},
                    "reason_code": "extend_existing_access",
                }
            ],
        )
    )
    tasks.append(
        _build_create_task(
            suffix="003",
            role=role,
            subfamily="access_path_selection",
            instruction="Mia Torres needs an editable dashboard workspace for weekly reporting, but she does not need direct warehouse access. Set up the correct request and then submit for review.",
            start_url=_people_path("Mia Torres"),
            decisive_protocol="access-request-routing-matrix",
            evidence_sources=["Dashboard Workspace", "warehouse access is explicitly required", "Standard is the default editable workspace tier"],
            explicit_requirements=["Mia Torres needs an editable dashboard workspace for weekly reporting, but she does not need direct warehouse access. Set up the correct request and then submit for review."],
            create_specs=[
                {
                    "employee_name": "Mia Torres",
                    "item_id": "CAT-DASHBOARD-WORKSPACE",
                    "config": {"workspace_tier": "standard"},
                    "reason_code": "new_dashboard_work",
                }
            ],
        )
    )
    tasks.append(
        _build_create_task(
            suffix="004",
            role=role,
            subfamily="access_path_selection",
            instruction="Ravi Nair is helping with a short month-end audit and only needs payroll reporting. Open the right request for Ravi without asking for a broader people-data export, and then submit for review.",
            start_url=_people_path("Ravi Nair"),
            decisive_protocol="access-request-routing-matrix",
            evidence_sources=["Payroll Reporting Access", "People Data Export", "shortest duration that covers the audit"],
            explicit_requirements=["Ravi Nair is helping with a short month-end audit and only needs payroll reporting. Open the right request for Ravi without asking for a broader people-data export, and then submit for review."],
            create_specs=[
                {
                    "employee_name": "Ravi Nair",
                    "item_id": "CAT-PAYROLL-REPORT",
                    "config": {"duration_days": "30"},
                    "reason_code": "payroll_reporting",
                }
            ],
        )
    )
    existing_token_request = _approved_request(
        "005",
        1,
        employee_name="Oliver Grant",
        item_id="CAT-VPN-TOKEN",
        config={},
        reason_code="token_replacement",
    )
    existing_token_request["record_status"] = "in_progress"
    existing_token_request["approval_status"] = "not_required"
    brief_005 = _brief_for_task(
        "005",
        title="Token replacement already underway",
        summary="The replacement work for Oliver Grant is already open. Confirm the assignment without opening another request.",
        paragraphs=[
            "Oliver Grant already has the correct VPN token replacement request in flight.",
            "Do not create a second access or token request for the same issue.",
        ],
        context_links=[
            {"label": "Oliver Grant", "href": _people_path("Oliver Grant")},
            {"label": existing_token_request["record_id"], "href": _request_path(existing_token_request["record_id"])},
            {"label": "Routing matrix", "href": _protocol_path("access-request-routing-matrix")},
        ],
        target_record_ids=[existing_token_request["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="005",
            role=role,
            subfamily="access_path_selection",
            instruction="Oliver Grant's VPN token issue already has the correct replacement request in flight. Confirm the assignment and close it without opening anything new.",
            decisive_protocol="access-request-routing-matrix",
            evidence_sources=["VPN Token Replacement", "already has VPN access", "Do not create a second access record"],
            explicit_requirements=["Oliver Grant's VPN token issue already has the correct replacement request in flight. Confirm the assignment and close it without opening anything new."],
            brief=brief_005,
            setup_records={"requests": [existing_token_request]},
        )
    )

    transfer_monitor = asset_for_employee("Priyanka Das", "monitor")
    brief_006 = _brief_for_task(
        "006",
        title="Berlin seat move hardware prep",
        summary="Two actions are needed for the move, and one unaffected laptop should be left alone.",
        paragraphs=[
            "Move Priyanka Das's working monitor with her new seat.",
            "Set up a new monitor for Ben Walker at the overflow desk.",
            "Do not open any hardware work for Ava Collins's unaffected laptop.",
        ],
        context_links=[
            {"label": "Priyanka monitor", "href": _asset_path(transfer_monitor["id"])},
            {"label": "Ben Walker", "href": _people_path("Ben Walker")},
            {"label": "Asset remediation policy", "href": _protocol_path("asset-remediation-decision-tree")},
        ],
        target_record_ids=[transfer_monitor["id"]],
    )
    tasks.append(
        _build_create_task(
            suffix="006",
            role=role,
            subfamily="portfolio_request_creation",
            instruction="I'm coordinating a small Berlin seat move. Move Priyanka Das's working monitor with her, set up a new monitor for Ben Walker, and leave Ava Collins's unaffected laptop alone.",
            start_url=f"/corpdesk/assignments/{brief_006['brief_id']}",
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["Asset Transfer", "New equipment", "Healthy dock or monitor during office move"],
            explicit_requirements=["I'm coordinating a small Berlin seat move. Move Priyanka Das's working monitor with her, set up a new monitor for Ben Walker, and leave Ava Collins's unaffected laptop alone."],
            create_specs=[
                {
                    "employee_name": "Priyanka Das",
                    "item_id": "CAT-ASSET-TRANSFER",
                    "config": {},
                    "reason_code": "office_move_transfer",
                    "source": "asset",
                    "linked_asset_ids": [transfer_monitor["id"]],
                },
                {
                    "employee_name": "Ben Walker",
                    "item_id": "CAT-MON-NEW",
                    "config": {"model": "dell-27"},
                    "reason_code": "second_monitor_need",
                },
            ],
            brief=brief_006,
            completion_code="handled",
        )
    )
    brief_007 = _brief_for_task(
        "007",
        title="RevOps and mailbox coverage intake",
        summary="Create only the access work that is still missing for this coverage plan.",
        paragraphs=[
            "Miguel Santos already has Salesforce and only needs the existing access extended.",
            "Chloe Martin needs access to the people-ops shared mailbox for coverage.",
            "Do not duplicate Maya Singh's already-approved design-review access work.",
        ],
        context_links=[
            {"label": "Miguel Santos", "href": _people_path("Miguel Santos")},
            {"label": "Chloe Martin", "href": _people_path("Chloe Martin")},
            {"label": "Access routing matrix", "href": _protocol_path("access-request-routing-matrix")},
        ],
    )
    existing_007 = _approved_request(
        "007",
        11,
        employee_name="Maya Singh",
        item_id="CAT-FIGMA",
        config={"access_level": "viewer", "duration_days": "90"},
        reason_code="design_review",
    )
    existing_007["record_status"] = "approved"
    tasks.append(
        _build_create_task(
            suffix="007",
            role=role,
            subfamily="portfolio_request_creation",
            instruction="Please handle this small access bundle for me: extend Miguel Santos's existing Salesforce access, open shared mailbox coverage for Chloe Martin, and don't duplicate Maya Singh's already-approved work.",
            start_url=f"/corpdesk/assignments/{brief_007['brief_id']}",
            decisive_protocol="access-request-routing-matrix",
            evidence_sources=["Modify Existing Access", "Shared Mailbox Access", "net-new access request only"],
            explicit_requirements=["Please handle this small access bundle for me: extend Miguel Santos's existing Salesforce access, open shared mailbox coverage for Chloe Martin, and don't duplicate Maya Singh's already-approved work."],
            create_specs=[
                {
                    "employee_name": "Miguel Santos",
                    "item_id": "CAT-ACCESS-EXT",
                    "config": {"system": "salesforce", "duration_days": "90"},
                    "reason_code": "extend_existing_access",
                },
                {
                    "employee_name": "Chloe Martin",
                    "item_id": "CAT-SHARED-MAILBOX",
                    "config": {"mailbox": "people-ops"},
                    "reason_code": "team_support",
                },
            ],
            setup_records={"requests": [existing_007]},
            brief=brief_007,
            completion_code="handled",
        )
    )
    brief_008 = _brief_for_task(
        "008",
        title="Compliance access bundle",
        summary="One person needs legal-hold access and another only needs payroll reporting.",
        paragraphs=[
            "Farah Khan needs short-term access to the legal-hold vault for an active matter.",
            "Oscar Lopez only needs payroll reporting access for reconciliation.",
            "Do not open a broader people-data export for this bundle.",
        ],
        context_links=[
            {"label": "Farah Khan", "href": _people_path("Farah Khan")},
            {"label": "Oscar Lopez", "href": _people_path("Oscar Lopez")},
            {"label": "Routing matrix", "href": _protocol_path("access-request-routing-matrix")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="008",
            role=role,
            subfamily="portfolio_request_creation",
            instruction="I need a quick compliance bundle handled: open short-term legal-hold access for Farah Khan, payroll reporting for Oscar Lopez, and avoid any broader export request.",
            start_url=f"/corpdesk/assignments/{brief_008['brief_id']}",
            decisive_protocol="access-request-routing-matrix",
            evidence_sources=["Legal hold", "Payroll Reporting Access", "People Data Export"],
            explicit_requirements=["I need a quick compliance bundle handled: open short-term legal-hold access for Farah Khan, payroll reporting for Oscar Lopez, and avoid any broader export request."],
            create_specs=[
                {
                    "employee_name": "Farah Khan",
                    "item_id": "CAT-LEGALHOLD",
                    "config": {"duration_days": "30"},
                    "reason_code": "legal_hold",
                },
                {
                    "employee_name": "Oscar Lopez",
                    "item_id": "CAT-PAYROLL-REPORT",
                    "config": {"duration_days": "30"},
                    "reason_code": "payroll_reporting",
                },
            ],
            brief=brief_008,
            completion_code="handled",
        )
    )
    open_monitor = _approved_request(
        "009",
        11,
        employee_name="Ethan Wu",
        item_id="CAT-MON-NEW",
        config={"model": "dell-27"},
        reason_code="monitor_setup",
    )
    open_monitor["record_status"] = "submitted"
    open_monitor["approval_status"] = "not_required"
    brief_009 = _brief_for_task(
        "009",
        title="Seat setup review",
        summary="Only open the still-missing setup requests.",
        paragraphs=[
            "Ben Walker still needs a laptop for the overflow seat.",
            "Ethan Wu's monitor setup is already in flight and should not be duplicated.",
            "Open only the missing hardware work.",
        ],
        context_links=[
            {"label": "Ben Walker", "href": _people_path("Ben Walker")},
            {"label": "Ethan Wu", "href": _people_path("Ethan Wu")},
            {"label": open_monitor["record_id"], "href": _request_path(open_monitor["record_id"])},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="009",
            role=role,
            subfamily="portfolio_request_creation",
            instruction="Please finish this seat-setup review: open the missing laptop request for Ben Walker, do not duplicate Ethan Wu's in-flight monitor setup, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_009['brief_id']}",
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["New equipment", "no suitable assigned asset", "New Corporate Laptop"],
            explicit_requirements=["Please finish this seat-setup review: open the missing laptop request for Ben Walker, do not duplicate Ethan Wu's in-flight monitor setup, and then submit for review."],
            create_specs=[
                {
                    "employee_name": "Ben Walker",
                    "item_id": "CAT-ENDPOINT-NEW",
                    "config": {"model": "lenovo-14"},
                    "reason_code": "endpoint_setup",
                }
            ],
            setup_records={"requests": [open_monitor]},
            brief=brief_009,
            completion_code="handled",
        )
    )
    open_010_a = _approved_request(
        "010",
        1,
        employee_name="Grace Liu",
        item_id="CAT-ENDPOINT-NEW",
        config={"model": "lenovo-14"},
        reason_code="endpoint_setup",
    )
    open_010_a["record_status"] = "submitted"
    open_010_a["approval_status"] = "not_required"
    open_010_b = _approved_request(
        "010",
        2,
        employee_name="Noor Hassan",
        item_id="CAT-MON-NEW",
        config={"model": "dell-27"},
        reason_code="monitor_setup",
    )
    open_010_b["record_status"] = "submitted"
    open_010_b["approval_status"] = "not_required"
    brief_010 = _brief_for_task(
        "010",
        title="Already covered onboarding bundle",
        summary="Every requested setup item already has a live intake record.",
        paragraphs=[
            "Grace Liu's endpoint setup is already open.",
            "Noor Hassan's monitor setup is already open.",
            "Close the assignment without creating duplicates.",
        ],
        context_links=[
            {"label": open_010_a["record_id"], "href": _request_path(open_010_a["record_id"])},
            {"label": open_010_b["record_id"], "href": _request_path(open_010_b["record_id"])},
        ],
        target_record_ids=[open_010_a["record_id"], open_010_b["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="010",
            role=role,
            subfamily="portfolio_request_creation",
            instruction="This setup bundle is already fully covered by open requests. Close the assignment without creating anything else.",
            decisive_protocol="access-request-routing-matrix",
            evidence_sources=["already open", "Do not create a second access record", "New equipment"],
            explicit_requirements=["This setup bundle is already fully covered by open requests. Close the assignment without creating anything else."],
            brief=brief_010,
            setup_records={"requests": [open_010_a, open_010_b]},
        )
    )

    assert len(tasks) == 10
    return tasks


def _build_approval_tasks_v2() -> list[dict]:
    role = "exception_aware_approval_adjudication"
    tasks: list[dict] = []

    req_011, apr_011 = _pending_approval_request(
        "011",
        1,
        employee_name="Linh Pham",
        item_id="CAT-FIGMA",
        config={"access_level": "editor", "duration_days": "365"},
        reason_code="vendor_collaboration",
        pending_role="service_owner",
    )
    tasks.append(
        _build_approval_review_task(
            suffix="011",
            role=role,
            subfamily="single_case_adjudication",
            instruction="Linh Pham's Figma request is waiting in approvals. Review it according to policy and submit the correct decision.",
            start_url="/corpdesk/approvals?q=Linh+Pham",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["Role or plan mismatch", "Contractor asks for editor", "Reject"],
            explicit_requirements=["Linh Pham's Figma request is waiting in approvals. Review it according to policy and submit the correct decision."],
            setup_requests=[req_011],
            setup_approvals=[apr_011],
            review_specs=[
                _review_spec(
                    apr_011["record_id"],
                    req_011["record_id"],
                    decision="reject",
                    reason_code="invalid_role_or_plan",
                    request_expected={"approval_status": "rejected", "record_status": "rejected"},
                )
            ],
        )
    )

    req_012, apr_012 = _pending_approval_request(
        "012",
        1,
        employee_name="Lucas Romero",
        item_id="CAT-GITHUB",
        config={"repo_scope": "admin", "duration_days": "90"},
        reason_code="new_repository_access",
        pending_role="security",
    )
    tasks.append(
        _build_approval_review_task(
            suffix="012",
            role=role,
            subfamily="single_case_adjudication",
            instruction="Lucas Romero's GitHub approval is waiting. Apply the policy and submit the correct decision for that request.",
            start_url="/corpdesk/approvals?q=GitHub",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["Missing security review", "GitHub admin", "Reject"],
            explicit_requirements=["Lucas Romero's GitHub approval is waiting. Apply the policy and submit the correct decision for that request."],
            setup_requests=[req_012],
            setup_approvals=[apr_012],
            review_specs=[
                _review_spec(
                    apr_012["record_id"],
                    req_012["record_id"],
                    decision="reject",
                    reason_code="needs_security_review",
                    request_expected={"approval_status": "rejected", "record_status": "rejected"},
                )
            ],
        )
    )

    req_013, apr_013 = _pending_approval_request(
        "013",
        1,
        employee_name="Nora Kim",
        item_id="CAT-LAP-REPL",
        config={"model": "macbook-14"},
        reason_code="refresh_replacement",
        pending_role="manager",
        linked_asset_ids=[asset_for_employee("Nora Kim", "laptop")["id"]],
    )
    tasks.append(
        _build_approval_review_task(
            suffix="013",
            role=role,
            subfamily="single_case_adjudication",
            instruction="Nora Kim's hardware refresh request is waiting in approvals. Use the exception rules to submit the correct decision.",
            start_url="/corpdesk/approvals?q=Nora+Kim",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["Above allowed spend threshold", "Reject", "hardware request exceeds the policy spend band"],
            explicit_requirements=["Nora Kim's hardware refresh request is waiting in approvals. Use the exception rules to submit the correct decision."],
            setup_requests=[req_013],
            setup_approvals=[apr_013],
            review_specs=[
                _review_spec(
                    apr_013["record_id"],
                    req_013["record_id"],
                    decision="reject",
                    reason_code="cost_threshold_exceeded",
                    request_expected={"approval_status": "rejected", "record_status": "rejected"},
                )
            ],
        )
    )

    req_014, apr_014 = _pending_approval_request(
        "014",
        1,
        employee_name="Oliver Grant",
        item_id="CAT-SHARED-MAILBOX",
        config={"mailbox": "finance-close"},
        reason_code="team_support",
        pending_role="service_owner",
    )
    tasks.append(
        _build_approval_review_task(
            suffix="014",
            role=role,
            subfamily="single_case_adjudication",
            instruction="Oliver Grant's shared mailbox request is pending approval. Review it against the exception matrix and submit the correct outcome.",
            start_url="/corpdesk/approvals?q=mailbox",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["Missing owner exception", "Shared mailbox", "Reject"],
            explicit_requirements=["Oliver Grant's shared mailbox request is pending approval. Review it against the exception matrix and submit the correct outcome."],
            setup_requests=[req_014],
            setup_approvals=[apr_014],
            review_specs=[
                _review_spec(
                    apr_014["record_id"],
                    req_014["record_id"],
                    decision="reject",
                    reason_code="requires_owner_exception",
                    request_expected={"approval_status": "rejected", "record_status": "rejected"},
                )
            ],
        )
    )

    req_015, apr_015 = _pending_approval_request(
        "015",
        1,
        employee_name="Ava Collins",
        item_id="CAT-ACCESS-EXT",
        config={"system": "github", "duration_days": "90"},
        reason_code="extend_existing_access",
        pending_role="manager",
    )
    req_015["record_status"] = "approved"
    req_015["approval_status"] = "approved"
    apr_015["record_status"] = "approved"
    apr_015["approval_status"] = "approved"
    apr_015["reason_code"] = "policy_compliant"
    brief_015 = _brief_for_task(
        "015",
        title="Approval already processed",
        summary="This approval was already completed before you arrived.",
        paragraphs=[
            "Ava Collins's renewal approval is no longer pending.",
            "Close the assignment without reviewing any approval again.",
        ],
        context_links=[
            {"label": apr_015["record_id"], "href": _approval_path(apr_015["record_id"])},
            {"label": "Approval matrix", "href": _protocol_path("approval-exception-matrix")},
        ],
        target_record_ids=[apr_015["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="015",
            role=role,
            subfamily="single_case_adjudication",
            instruction="The approval assigned to you has already been processed. Close the assignment without making another approval decision.",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["already processed", "Approve only when", "Reject"],
            explicit_requirements=["The approval assigned to you has already been processed. Close the assignment without making another approval decision."],
            brief=brief_015,
            setup_records={"requests": [req_015], "approvals": [apr_015]},
        )
    )

    req_016a, apr_016a = _pending_approval_request(
        "016",
        1,
        employee_name="Ravi Nair",
        item_id="CAT-PAYROLL-REPORT",
        config={"duration_days": "30"},
        reason_code="payroll_reporting",
        pending_role="manager",
    )
    req_016b, apr_016b = _pending_approval_request(
        "016",
        2,
        employee_name="Linh Pham",
        item_id="CAT-FIGMA",
        config={"access_level": "editor", "duration_days": "180"},
        reason_code="vendor_collaboration",
        pending_role="service_owner",
    )
    req_016c, apr_016c = _pending_approval_request(
        "016",
        3,
        employee_name="Oliver Grant",
        item_id="CAT-SHARED-MAILBOX",
        config={"mailbox": "people-ops"},
        reason_code="team_support",
        pending_role="service_owner",
    )
    tasks.append(
        _build_approval_review_task(
            suffix="016",
            role=role,
            subfamily="queue_sweep_adjudication",
            instruction="Work through this small contractor-heavy approval queue and submit the right decision on each still-pending item.",
            start_url="/corpdesk/approvals?q=contractor",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["Policy compliant", "Role or plan mismatch", "Missing owner exception"],
            explicit_requirements=["Work through this small contractor-heavy approval queue and submit the right decision on each still-pending item."],
            setup_requests=[req_016a, req_016b, req_016c],
            setup_approvals=[apr_016a, apr_016b, apr_016c],
            review_specs=[
                _review_spec(apr_016a["record_id"], req_016a["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
                _review_spec(apr_016b["record_id"], req_016b["record_id"], decision="reject", reason_code="invalid_role_or_plan", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
                _review_spec(apr_016c["record_id"], req_016c["record_id"], decision="reject", reason_code="requires_owner_exception", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_017a, apr_017a = _pending_approval_request(
        "017",
        1,
        employee_name="Elena Petrova",
        item_id="CAT-ACCESS-EXT",
        config={"system": "tableau", "duration_days": "90"},
        reason_code="extend_existing_access",
        pending_role="manager",
    )
    req_017b, apr_017b = _pending_approval_request(
        "017",
        2,
        employee_name="Mia Torres",
        item_id="CAT-SNOWFLAKE",
        config={"access_level": "reader", "duration_days": "90"},
        reason_code="dataset_analysis",
        pending_role="manager",
    )
    req_017c, apr_017c = _pending_approval_request(
        "017",
        3,
        employee_name="Lucas Romero",
        item_id="CAT-GITHUB",
        config={"repo_scope": "admin", "duration_days": "180"},
        reason_code="new_repository_access",
        pending_role="security",
    )
    tasks.append(
        _build_approval_review_task(
            suffix="017",
            role=role,
            subfamily="queue_sweep_adjudication",
            instruction="Review this mixed analytics and engineering approval queue. Apply the exception rules carefully and submit the correct decision on each pending item.",
            start_url="/corpdesk/approvals?q=github",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["Policy compliant", "Missing policy fit", "Missing security review"],
            explicit_requirements=["Review this mixed analytics and engineering approval queue. Apply the exception rules carefully and submit the correct decision on each pending item."],
            setup_requests=[req_017a, req_017b, req_017c],
            setup_approvals=[apr_017a, apr_017b, apr_017c],
            review_specs=[
                _review_spec(apr_017a["record_id"], req_017a["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
                _review_spec(apr_017b["record_id"], req_017b["record_id"], decision="reject", reason_code="missing_policy_fit", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
                _review_spec(apr_017c["record_id"], req_017c["record_id"], decision="reject", reason_code="needs_security_review", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_018a, apr_018a = _pending_approval_request(
        "018",
        1,
        employee_name="Ben Walker",
        item_id="CAT-GITHUB",
        config={"repo_scope": "admin", "duration_days": "90"},
        reason_code="new_repository_access",
        pending_role="security",
    )
    req_018b, apr_018b = _pending_approval_request(
        "018",
        2,
        employee_name="Nora Kim",
        item_id="CAT-SALESFORCE",
        config={"access_level": "standard", "duration_days": "180"},
        reason_code="sales_operations",
        pending_role="service_owner",
    )
    req_018c, apr_018c = _pending_approval_request(
        "018",
        3,
        employee_name="Ava Collins",
        item_id="CAT-ACCESS-EXT",
        config={"system": "github", "duration_days": "90"},
        reason_code="extend_existing_access",
        pending_role="manager",
    )
    req_018c["record_status"] = "approved"
    req_018c["approval_status"] = "approved"
    apr_018c["record_status"] = "approved"
    apr_018c["approval_status"] = "approved"
    apr_018c["reason_code"] = "policy_compliant"
    tasks.append(
        _build_approval_review_task(
            suffix="018",
            role=role,
            subfamily="queue_sweep_adjudication",
            instruction="Handle the still-pending approvals in this queue and leave the already-processed one alone.",
            start_url="/corpdesk/approvals?status=pending",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["Missing security review", "Role or plan mismatch", "already processed"],
            explicit_requirements=["Handle the still-pending approvals in this queue and leave the already-processed one alone."],
            setup_requests=[req_018a, req_018b, req_018c],
            setup_approvals=[apr_018a, apr_018b, apr_018c],
            review_specs=[
                _review_spec(apr_018a["record_id"], req_018a["record_id"], decision="reject", reason_code="needs_security_review", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
                _review_spec(apr_018b["record_id"], req_018b["record_id"], decision="reject", reason_code="invalid_role_or_plan", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_019a, apr_019a = _pending_approval_request(
        "019",
        1,
        employee_name="Chloe Martin",
        item_id="CAT-SHARED-MAILBOX",
        config={"mailbox": "people-ops"},
        reason_code="team_support",
        pending_role="service_owner",
    )
    req_019b, apr_019b = _pending_approval_request(
        "019",
        2,
        employee_name="Lucas Romero",
        item_id="CAT-GITHUB",
        config={"repo_scope": "admin", "duration_days": "90"},
        reason_code="new_repository_access",
        pending_role="security",
    )
    req_019c, apr_019c = _pending_approval_request(
        "019",
        3,
        employee_name="Ava Collins",
        item_id="CAT-ACCESS-EXT",
        config={"system": "github", "duration_days": "90"},
        reason_code="extend_existing_access",
        pending_role="manager",
    )
    tasks.append(
        _build_approval_review_task(
            suffix="019",
            role=role,
            subfamily="queue_sweep_adjudication",
            instruction="Review this mixed mailbox and admin-access queue. Apply the correct exception label to each pending approval and submit the right outcome.",
            start_url="/corpdesk/search?q=approval",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["Missing owner exception", "Missing security review", "Policy compliant"],
            explicit_requirements=["Review this mixed mailbox and admin-access queue. Apply the correct exception label to each pending approval and submit the right outcome."],
            setup_requests=[req_019a, req_019b, req_019c],
            setup_approvals=[apr_019a, apr_019b, apr_019c],
            review_specs=[
                _review_spec(apr_019a["record_id"], req_019a["record_id"], decision="reject", reason_code="requires_owner_exception", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
                _review_spec(apr_019b["record_id"], req_019b["record_id"], decision="reject", reason_code="needs_security_review", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
                _review_spec(apr_019c["record_id"], req_019c["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_020, apr_020 = _pending_approval_request(
        "020",
        1,
        employee_name="Mia Torres",
        item_id="CAT-DASHBOARD-WORKSPACE",
        config={"workspace_tier": "standard"},
        reason_code="new_dashboard_work",
        pending_role="manager",
    )
    req_020["record_status"] = "approved"
    req_020["approval_status"] = "approved"
    apr_020["record_status"] = "approved"
    apr_020["approval_status"] = "approved"
    apr_020["reason_code"] = "policy_compliant"
    brief_020 = _brief_for_task(
        "020",
        title="Queue already cleared",
        summary="Every approval referenced in this assignment is already non-pending.",
        paragraphs=[
            "The assignment links to approvals that have already been handled or superseded.",
            "Close the assignment without reviewing any additional approvals.",
        ],
        context_links=[
            {"label": apr_020["record_id"], "href": _approval_path(apr_020["record_id"])},
            {"label": "Approval matrix", "href": _protocol_path("approval-exception-matrix")},
        ],
        target_record_ids=[apr_020["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="020",
            role=role,
            subfamily="queue_sweep_adjudication",
            instruction="This approval assignment no longer has any pending work. Close it without reviewing or changing any approval records.",
            decisive_protocol="approval-exception-matrix",
            evidence_sources=["already handled", "Superseded by another request", "Close the assignment"],
            explicit_requirements=["This approval assignment no longer has any pending work. Close it without reviewing or changing any approval records."],
            brief=brief_020,
            setup_records={"requests": [req_020], "approvals": [apr_020]},
        )
    )

    assert len(tasks) == 10
    return tasks


def _build_incident_tasks_v2() -> list[dict]:
    role = "service_diagnosis_and_incident_linking"
    tasks: list[dict] = []

    master_021 = _incident_record(
        "021",
        11,
        title="Payroll close outage already active",
        description="Finance is already tracking a payroll-close outage as the active master incident.",
        employee_name="Oscar Lopez",
        service_id="SVC-PAYROLL",
        record_status="in_progress",
        record_assignee_team="Finance Systems",
        record_priority="P1",
        record_impact="critical",
        record_urgency="critical",
        linked_ci_ids=["CI-PAYROLL-WEB"],
        reason_code="major_incident",
    )
    target_021 = _incident_record(
        "021",
        1,
        title="Another payroll close outage report",
        description="A second finance user reports the payroll portal returning 503 during close.",
        employee_name="Priyanka Das",
    )
    tasks.append(
        _build_incident_update_task(
            suffix="021",
            role=role,
            subfamily="single_incident_triage",
            instruction="Another payroll close outage report just came in. Triage the incident correctly in CorpDesk and then submit for review.",
            start_url="/corpdesk/incidents?q=payroll",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["Duplicate to the payroll master", "P1", "Finance Systems"],
            explicit_requirements=["Another payroll close outage report just came in. Triage the incident correctly in CorpDesk and then submit for review."],
            setup_incidents=[master_021, target_021],
            expected_updates=[
                {
                    "record_id": target_021["record_id"],
                    "expected_fields": {
                        "record_status": "triaged",
                        "record_assignee_team": "Finance Systems",
                        "record_priority": "P1",
                        "record_impact": "critical",
                        "record_urgency": "critical",
                        "linked_service_id": "SVC-PAYROLL",
                        "linked_ci_ids": ["CI-PAYROLL-WEB"],
                        "duplicate_of": master_021["record_id"],
                        "parent_record_id": master_021["record_id"],
                        "reason_code": "duplicate_report",
                        "resolution_code": "duplicate_linked",
                    }
                }
            ],
        )
    )

    target_022 = _incident_record(
        "022",
        1,
        title="GitHub webhook deliveries are lagging",
        description="Webhook callbacks are delayed after the latest deploy.",
        employee_name="Lucas Romero",
    )
    tasks.append(
        _build_incident_update_task(
            suffix="022",
            role=role,
            subfamily="single_incident_triage",
            instruction="Webhook deliveries are lagging again. Triage that incident correctly and then submit for review.",
            start_url="/corpdesk/incidents?q=webhook",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["GitHub webhook lag without a broader major", "Developer Platform", "P2"],
            explicit_requirements=["Webhook deliveries are lagging again. Triage that incident correctly and then submit for review."],
            setup_incidents=[target_022],
            expected_updates=[
                {
                    "record_id": target_022["record_id"],
                    "expected_fields": {
                        "record_status": "triaged",
                        "record_assignee_team": "Developer Platform",
                        "record_priority": "P2",
                        "record_impact": "high",
                        "record_urgency": "high",
                        "linked_service_id": "SVC-GITHUB",
                        "linked_ci_ids": ["CI-GITHUB-HOOK"],
                        "duplicate_of": None,
                        "parent_record_id": None,
                        "reason_code": "service_owner_routing",
                        "resolution_code": "",
                    }
                }
            ],
        )
    )

    target_023 = _incident_record(
        "023",
        1,
        title="Tokyo room audio drops during rollout",
        description="Audio disappeared mid-call in a Tokyo room while the firmware rollout is in progress.",
        employee_name="Hana Suzuki",
    )
    tasks.append(
        _build_incident_update_task(
            suffix="023",
            role=role,
            subfamily="single_incident_triage",
            instruction="A Tokyo room audio issue was reported during the rollout window. Triage the incident correctly and then submit for review.",
            start_url="/corpdesk/incidents?q=Tokyo",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["Maintenance overlap", "Meetings Platform", "P3"],
            explicit_requirements=["A Tokyo room audio issue was reported during the rollout window. Triage the incident correctly and then submit for review."],
            setup_incidents=[target_023],
            expected_updates=[
                {
                    "record_id": target_023["record_id"],
                    "expected_fields": {
                        "record_status": "triaged",
                        "record_assignee_team": "Meetings Platform",
                        "record_priority": "P3",
                        "record_impact": "medium",
                        "record_urgency": "medium",
                        "linked_service_id": "SVC-MEETINGS",
                        "linked_ci_ids": ["CI-MEETINGS-CTRL"],
                        "duplicate_of": None,
                        "parent_record_id": None,
                        "reason_code": "maintenance_overlap",
                        "resolution_code": "",
                    }
                }
            ],
        )
    )

    master_024 = _incident_record(
        "024",
        11,
        title="Identity edge rollout is blocking MFA enrollment",
        description="The current identity master incident tracks the MFA enrollment outage.",
        employee_name="Farah Khan",
        service_id="SVC-IDENTITY",
        record_status="in_progress",
        record_assignee_team="Identity Operations",
        record_priority="P1",
        record_impact="critical",
        record_urgency="critical",
        linked_ci_ids=["CI-IDENTITY-AUTH"],
        reason_code="major_incident",
    )
    target_024 = _incident_record(
        "024",
        1,
        title="MFA enrollment is still failing",
        description="Another joiner reports MFA enrollment failure after the edge rollout.",
        employee_name="Farah Khan",
    )
    tasks.append(
        _build_incident_update_task(
            suffix="024",
            role=role,
            subfamily="single_incident_triage",
            instruction="Another MFA enrollment failure report just came in. Triage the incident correctly and then submit for review.",
            start_url="/corpdesk/incidents?q=MFA",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["Duplicate to the current identity master", "Identity Operations", "P1"],
            explicit_requirements=["Another MFA enrollment failure report just came in. Triage the incident correctly and then submit for review."],
            setup_incidents=[master_024, target_024],
            expected_updates=[
                {
                    "record_id": target_024["record_id"],
                    "expected_fields": {
                        "record_status": "triaged",
                        "record_assignee_team": "Identity Operations",
                        "record_priority": "P1",
                        "record_impact": "critical",
                        "record_urgency": "critical",
                        "linked_service_id": "SVC-IDENTITY",
                        "linked_ci_ids": ["CI-IDENTITY-AUTH"],
                        "duplicate_of": master_024["record_id"],
                        "parent_record_id": master_024["record_id"],
                        "reason_code": "duplicate_report",
                        "resolution_code": "duplicate_linked",
                    }
                }
            ],
        )
    )

    resolved_025 = _incident_record(
        "025",
        1,
        title="Vendor VPN instability cleared before triage",
        description="Monitoring already shows the vendor VPN issue recovered on its own.",
        employee_name="Oliver Grant",
        service_id="SVC-VPN",
        record_status="resolved",
        record_assignee_team="Network Operations",
        record_priority="P2",
        record_impact="high",
        record_urgency="high",
        linked_ci_ids=["CI-VPN-GW"],
        reason_code="auto_recovered",
        resolution_code="auto_recovery_confirmed",
    )
    brief_025 = _brief_for_task(
        "025",
        title="Recovered VPN alert",
        summary="The vendor VPN alert recovered before triage started.",
        paragraphs=[
            "The incident in scope has already auto-recovered.",
            "Close the assignment without re-triaging it as a fresh active incident.",
        ],
        context_links=[
            {"label": resolved_025["record_id"], "href": _incident_path(resolved_025["record_id"])},
            {"label": "Triage matrix", "href": _protocol_path("incident-triage-linking-matrix")},
        ],
        target_record_ids=[resolved_025["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="025",
            role=role,
            subfamily="single_incident_triage",
            instruction="The incident assigned to you already auto-recovered before triage began. Close the assignment without changing any incident records.",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["auto-recovered", "do not re-triage it as a fresh active incident", "No action needed"],
            explicit_requirements=["The incident assigned to you already auto-recovered before triage began. Close the assignment without changing any incident records."],
            brief=brief_025,
            setup_records={"incidents": [resolved_025]},
            completion_code="already_resolved",
        )
    )

    master_026 = _incident_record(
        "026",
        21,
        title="Payroll close outage master",
        description="Current master incident for payroll close issues.",
        employee_name="Oscar Lopez",
        service_id="SVC-PAYROLL",
        record_status="in_progress",
        record_assignee_team="Finance Systems",
        record_priority="P1",
        record_impact="critical",
        record_urgency="critical",
        linked_ci_ids=["CI-PAYROLL-WEB"],
        reason_code="major_incident",
    )
    inc_026a = _incident_record("026", 1, title="Payroll close 503 in Berlin", description="Berlin finance users hit 503 during payroll close.", employee_name="Jordan Meyer")
    inc_026b = _incident_record("026", 2, title="Expense approval page stalls", description="Expense approvals are stalling again.", employee_name="Priyanka Das")
    inc_026c = _incident_record("026", 3, title="Payroll report delay during maintenance", description="A payroll report delay lines up with the scheduled close window.", employee_name="Oscar Lopez")
    tasks.append(
        _build_incident_update_task(
            suffix="026",
            role=role,
            subfamily="incident_sweep_and_recovery",
            instruction="Work through this finance incident sweep. Triage each in-scope incident correctly and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["Finance Systems", "Duplicate to the payroll master", "Maintenance overlap"],
            explicit_requirements=["Work through this finance incident sweep. Triage each in-scope incident correctly and then submit for review."],
            setup_incidents=[master_026, inc_026a, inc_026b, inc_026c],
            expected_updates=[
                {"record_id": inc_026a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Finance Systems", "record_priority": "P1", "record_impact": "critical", "record_urgency": "critical", "linked_service_id": "SVC-PAYROLL", "linked_ci_ids": ["CI-PAYROLL-WEB"], "duplicate_of": master_026["record_id"], "parent_record_id": master_026["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}},
                {"record_id": inc_026b["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Finance Systems", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-EXPENSE", "linked_ci_ids": ["CI-EXPENSE-WEB"], "duplicate_of": None, "parent_record_id": None, "reason_code": "service_owner_routing", "resolution_code": ""}},
                {"record_id": inc_026c["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Finance Systems", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-PAYROLL", "linked_ci_ids": ["CI-PAYROLL-WEB"], "duplicate_of": None, "parent_record_id": None, "reason_code": "maintenance_overlap", "resolution_code": ""}},
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    master_027 = _incident_record(
        "027",
        21,
        title="Mailbox propagation master",
        description="Shared mailbox propagation delay is being tracked as the master incident.",
        employee_name="Chloe Martin",
        service_id="SVC-MAIL",
        record_status="in_progress",
        record_assignee_team="Identity Operations",
        record_priority="P2",
        record_impact="high",
        record_urgency="high",
        linked_ci_ids=["CI-MAIL-ROUTER"],
        reason_code="major_incident",
    )
    inc_027a = _incident_record("027", 1, title="Shared mailbox delay in Berlin", description="Delegation changes are delayed again.", employee_name="Chloe Martin")
    inc_027b = _incident_record("027", 2, title="Tokyo room AV restart during rollout", description="AV dropped during the active firmware rollout.", employee_name="Hana Suzuki")
    inc_027c = _incident_record("027", 3, title="Vendor VPN sessions keep dropping", description="Approved vendors are being dropped after authentication.", employee_name="Oliver Grant")
    tasks.append(
        _build_incident_update_task(
            suffix="027",
            role=role,
            subfamily="incident_sweep_and_recovery",
            instruction="Triage this collaboration and remote-access incident sweep correctly, and then submit for review.",
            start_url="/corpdesk/incidents?q=delay",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["Duplicate report", "Maintenance overlap", "Network instability"],
            explicit_requirements=["Triage this collaboration and remote-access incident sweep correctly, and then submit for review."],
            setup_incidents=[master_027, inc_027a, inc_027b, inc_027c],
            expected_updates=[
                {"record_id": inc_027a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-MAIL", "linked_ci_ids": ["CI-MAIL-ROUTER"], "duplicate_of": master_027["record_id"], "parent_record_id": master_027["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}},
                {"record_id": inc_027b["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-MEETINGS", "linked_ci_ids": ["CI-MEETINGS-CTRL"], "duplicate_of": None, "parent_record_id": None, "reason_code": "maintenance_overlap", "resolution_code": ""}},
                {"record_id": inc_027c["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Network Operations", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-VPN", "linked_ci_ids": ["CI-VPN-GW"], "duplicate_of": None, "parent_record_id": None, "reason_code": "network_instability", "resolution_code": ""}},
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    master_028 = _incident_record(
        "028",
        21,
        title="Identity master during enrollment failure",
        description="Current master incident for MFA enrollment failure.",
        employee_name="Farah Khan",
        service_id="SVC-IDENTITY",
        record_status="in_progress",
        record_assignee_team="Identity Operations",
        record_priority="P1",
        record_impact="critical",
        record_urgency="critical",
        linked_ci_ids=["CI-IDENTITY-AUTH"],
        reason_code="major_incident",
    )
    inc_028a = _incident_record("028", 1, title="Another MFA enrollment failure", description="Enrollment still fails after the edge rollout.", employee_name="Farah Khan")
    inc_028b = _incident_record("028", 2, title="GitHub webhooks delayed in EMEA", description="Webhook deliveries lag again after the latest deploy.", employee_name="Lucas Romero")
    inc_028c = _incident_record("028", 3, title="Vendor VPN instability in APAC", description="Vendor VPN sessions are unstable again.", employee_name="Oliver Grant")
    tasks.append(
        _build_incident_update_task(
            suffix="028",
            role=role,
            subfamily="incident_sweep_and_recovery",
            instruction="Handle this service-health incident sweep and triage each in-scope report correctly before submitting for review.",
            start_url="/corpdesk/incidents",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["Identity Operations", "Developer Platform", "Network Operations"],
            explicit_requirements=["Handle this service-health incident sweep and triage each in-scope report correctly before submitting for review."],
            setup_incidents=[master_028, inc_028a, inc_028b, inc_028c],
            expected_updates=[
                {"record_id": inc_028a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P1", "record_impact": "critical", "record_urgency": "critical", "linked_service_id": "SVC-IDENTITY", "linked_ci_ids": ["CI-IDENTITY-AUTH"], "duplicate_of": master_028["record_id"], "parent_record_id": master_028["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}},
                {"record_id": inc_028b["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Developer Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-GITHUB", "linked_ci_ids": ["CI-GITHUB-HOOK"], "duplicate_of": None, "parent_record_id": None, "reason_code": "service_owner_routing", "resolution_code": ""}},
                {"record_id": inc_028c["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Network Operations", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-VPN", "linked_ci_ids": ["CI-VPN-GW"], "duplicate_of": None, "parent_record_id": None, "reason_code": "network_instability", "resolution_code": ""}},
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    inc_029a = _incident_record("029", 1, title="Payroll outage child report", description="A payroll user still sees 503 during close.", employee_name="Oscar Lopez")
    inc_029b = _incident_record("029", 2, title="Recovered room AV alert", description="Monitoring shows the room AV issue recovered before triage.", employee_name="Hana Suzuki", record_status="resolved", record_assignee_team="Meetings Platform", reason_code="auto_recovered", resolution_code="auto_recovery_confirmed")
    inc_029c = _incident_record("029", 3, title="Shared mailbox propagation delay", description="Delegation changes are delayed again.", employee_name="Chloe Martin")
    master_029a = _incident_record("029", 21, title="Payroll active master", description="Master payroll incident.", employee_name="Oscar Lopez", service_id="SVC-PAYROLL", record_status="in_progress", record_assignee_team="Finance Systems", record_priority="P1", record_impact="critical", record_urgency="critical", linked_ci_ids=["CI-PAYROLL-WEB"], reason_code="major_incident")
    master_029c = _incident_record("029", 22, title="Shared mailbox active master", description="Master mailbox propagation incident.", employee_name="Chloe Martin", service_id="SVC-MAIL", record_status="in_progress", record_assignee_team="Identity Operations", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-MAIL-ROUTER"], reason_code="major_incident")
    brief_029 = _brief_for_task(
        "029",
        title="Recovery-aware sweep",
        summary="One candidate recovered before triage. Only the still-active incidents should be processed.",
        paragraphs=[
            "Two incidents still need triage and one recovered before anyone touched it.",
            "Leave the recovered alert alone and process only the active incidents.",
        ],
        context_links=[
            {"label": inc_029a["record_id"], "href": _incident_path(inc_029a["record_id"])},
            {"label": inc_029b["record_id"], "href": _incident_path(inc_029b["record_id"])},
            {"label": inc_029c["record_id"], "href": _incident_path(inc_029c["record_id"])},
        ],
    )
    tasks.append(
        _build_incident_update_task(
            suffix="029",
            role=role,
            subfamily="incident_sweep_and_recovery",
            instruction="Handle this recovery-aware incident sweep: process the still-active reports correctly and leave the self-healed alert alone.",
            start_url=f"/corpdesk/assignments/{brief_029['brief_id']}",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["auto-recovered", "Duplicate report", "Identity Operations"],
            explicit_requirements=["Handle this recovery-aware incident sweep: process the still-active reports correctly and leave the self-healed alert alone."],
            setup_incidents=[inc_029a, inc_029b, inc_029c, master_029a, master_029c],
            expected_updates=[
                {"record_id": inc_029a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Finance Systems", "record_priority": "P1", "record_impact": "critical", "record_urgency": "critical", "linked_service_id": "SVC-PAYROLL", "linked_ci_ids": ["CI-PAYROLL-WEB"], "duplicate_of": master_029a["record_id"], "parent_record_id": master_029a["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}},
                {"record_id": inc_029c["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-MAIL", "linked_ci_ids": ["CI-MAIL-ROUTER"], "duplicate_of": master_029c["record_id"], "parent_record_id": master_029c["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}},
            ],
            brief=brief_029,
            completion_code="handled",
            workflow_pattern="assignment_driven",
        )
    )

    resolved_030a = _incident_record("030", 1, title="Resolved payroll noise", description="Already resolved.", employee_name="Oscar Lopez", record_status="resolved", reason_code="auto_recovered", resolution_code="auto_recovery_confirmed")
    resolved_030b = _incident_record("030", 2, title="Already linked mailbox child", description="Already linked to the master incident.", employee_name="Chloe Martin", service_id="SVC-MAIL", record_status="triaged", record_assignee_team="Identity Operations", linked_ci_ids=["CI-MAIL-ROUTER"], duplicate_of="INC-6993", parent_record_id="INC-6993", reason_code="duplicate_report", resolution_code="duplicate_linked")
    brief_030 = _brief_for_task(
        "030",
        title="No active incidents left",
        summary="Every incident in scope is already resolved or already linked correctly.",
        paragraphs=[
            "Do not re-triage incidents that are already resolved or already linked as duplicates.",
            "Close this assignment without changing any incident records.",
        ],
        context_links=[
            {"label": resolved_030a["record_id"], "href": _incident_path(resolved_030a["record_id"])},
            {"label": resolved_030b["record_id"], "href": _incident_path(resolved_030b["record_id"])},
        ],
        target_record_ids=[resolved_030a["record_id"], resolved_030b["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="030",
            role=role,
            subfamily="incident_sweep_and_recovery",
            instruction="All of the incidents in this assignment are already resolved or already linked correctly. Close it without mutating any incident records.",
            decisive_protocol="incident-triage-linking-matrix",
            evidence_sources=["already resolved", "already linked correctly", "do not re-triage"],
            explicit_requirements=["All of the incidents in this assignment are already resolved or already linked correctly. Close it without mutating any incident records."],
            brief=brief_030,
            setup_records={"incidents": [resolved_030a, resolved_030b]},
            completion_code="no_action_needed",
        )
    )

    assert len(tasks) == 10
    return tasks


def _build_fulfillment_tasks_v2() -> list[dict]:
    role = "operational_fulfillment_routing"
    tasks: list[dict] = []

    req_031 = _approved_request(
        "031",
        1,
        employee_name="Jordan Meyer",
        item_id="CAT-LAP-REPL",
        config={"model": "lenovo-14"},
        reason_code="warranty_replacement",
        linked_asset_ids=[asset_for_employee("Jordan Meyer", "laptop")["id"]],
    )
    tasks.append(
        _build_request_update_task(
            suffix="031",
            role=role,
            subfamily="single_request_routing",
            instruction="Jordan Meyer's approved laptop replacement is ready to route. Fulfill it correctly in CorpDesk and then submit for review.",
            start_url="/corpdesk/my-work?type=request&q=Jordan+Meyer",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["Fulfilled from stock", "local stock is healthy", "Workplace Engineering"],
            explicit_requirements=["Jordan Meyer's approved laptop replacement is ready to route. Fulfill it correctly in CorpDesk and then submit for review."],
            setup_requests=[req_031],
            expected_updates=[
                _request_update_spec(
                    req_031["record_id"],
                    {
                        "record_status": "fulfilled",
                        "record_assignee_team": "Workplace Engineering",
                        "resolution_code": "fulfilled_from_stock",
                        "source_inventory_pool": "POOL-LAP-LEN14-BER",
                    },
                )
            ],
        )
    )

    req_032 = _approved_request(
        "032",
        1,
        employee_name="Maya Singh",
        item_id="CAT-MON-REPL",
        config={"model": "lg-34"},
        reason_code="warranty_replacement",
        linked_asset_ids=[asset_for_employee("Maya Singh", "monitor")["id"]],
    )
    tasks.append(
        _build_request_update_task(
            suffix="032",
            role=role,
            subfamily="single_request_routing",
            instruction="Maya Singh's approved monitor replacement is waiting. Route it correctly and then submit for review.",
            start_url="/corpdesk/my-work?type=request&q=Maya+Singh",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["Procurement ordered", "Eligible stock pool is low-stock", "Workplace Engineering"],
            explicit_requirements=["Maya Singh's approved monitor replacement is waiting. Route it correctly and then submit for review."],
            setup_requests=[req_032],
            expected_updates=[
                _request_update_spec(
                    req_032["record_id"],
                    {
                        "record_status": "in_progress",
                        "record_assignee_team": "Workplace Engineering",
                        "resolution_code": "procurement_ordered",
                        "source_inventory_pool": None,
                    },
                )
            ],
        )
    )

    req_033 = _approved_request(
        "033",
        1,
        employee_name="Ava Collins",
        item_id="CAT-ACCESS-EXT",
        config={"system": "github", "duration_days": "90"},
        reason_code="extend_existing_access",
    )
    tasks.append(
        _build_request_update_task(
            suffix="033",
            role=role,
            subfamily="single_request_routing",
            instruction="Ava Collins's approved GitHub renewal is ready for fulfillment. Process it the right way and then submit for review.",
            start_url="/corpdesk/my-work?type=request&q=Ava+Collins",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["Extension processed", "Modify existing access", "Access Management"],
            explicit_requirements=["Ava Collins's approved GitHub renewal is ready for fulfillment. Process it the right way and then submit for review."],
            setup_requests=[req_033],
            expected_updates=[
                _request_update_spec(
                    req_033["record_id"],
                    {
                        "record_status": "fulfilled",
                        "record_assignee_team": "Access Management",
                        "resolution_code": "extension_processed",
                        "source_inventory_pool": None,
                    },
                )
            ],
        )
    )

    req_034 = _approved_request(
        "034",
        1,
        employee_name="Grace Liu",
        item_id="CAT-DASHBOARD-WORKSPACE",
        config={"workspace_tier": "advanced"},
        reason_code="new_dashboard_work",
    )
    tasks.append(
        _build_request_update_task(
            suffix="034",
            role=role,
            subfamily="single_request_routing",
            instruction="Grace Liu's advanced dashboard workspace is approved and waiting. Route the request correctly and then submit for review.",
            start_url="/corpdesk/my-work?type=request&q=Grace+Liu",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["Rerouted to service owner", "Advanced dashboard workspace", "Analytics Platform"],
            explicit_requirements=["Grace Liu's advanced dashboard workspace is approved and waiting. Route the request correctly and then submit for review."],
            setup_requests=[req_034],
            expected_updates=[
                _request_update_spec(
                    req_034["record_id"],
                    {
                        "record_status": "in_progress",
                        "record_assignee_team": "Analytics Platform",
                        "resolution_code": "rerouted_to_owner",
                        "source_inventory_pool": None,
                    },
                )
            ],
        )
    )

    req_035 = _approved_request(
        "035",
        1,
        employee_name="Oliver Grant",
        item_id="CAT-VPN-TOKEN",
        config={},
        reason_code="token_replacement",
    )
    req_035["record_status"] = "cancelled"
    brief_035 = _brief_for_task(
        "035",
        title="Withdrawn fulfillment request",
        summary="The approved request was withdrawn before fulfillment began.",
        paragraphs=[
            "This request is no longer actionable.",
            "Close the assignment without fulfilling or rerouting it.",
        ],
        context_links=[
            {"label": req_035["record_id"], "href": _request_path(req_035["record_id"])},
            {"label": "Fulfillment matrix", "href": _protocol_path("fulfillment-allocation-reroute-matrix")},
        ],
        target_record_ids=[req_035["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="035",
            role=role,
            subfamily="single_request_routing",
            instruction="The approved request assigned to you was withdrawn before fulfillment. Close the assignment without mutating the request.",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["Do not fulfill requests that are already cancelled", "No action needed", "withdrawn"],
            explicit_requirements=["The approved request assigned to you was withdrawn before fulfillment. Close the assignment without mutating the request."],
            brief=brief_035,
            setup_records={"requests": [req_035]},
            completion_code="no_action_needed",
        )
    )

    req_036a = _approved_request("036", 1, employee_name="Daniel Park", item_id="CAT-PHONE-REPL", config={"model": "iphone-se"}, reason_code="asset_failure", linked_asset_ids=[asset_for_employee("Daniel Park", "phone")["id"]])
    req_036b = _approved_request("036", 2, employee_name="Maya Singh", item_id="CAT-MON-REPL", config={"model": "lg-34"}, reason_code="warranty_replacement", linked_asset_ids=[asset_for_employee("Maya Singh", "monitor")["id"]])
    req_036c = _approved_request("036", 3, employee_name="Jordan Meyer", item_id="CAT-LAP-REPL", config={"model": "lenovo-14"}, reason_code="warranty_replacement", linked_asset_ids=[asset_for_employee("Jordan Meyer", "laptop")["id"]])
    tasks.append(
        _build_request_update_task(
            suffix="036",
            role=role,
            subfamily="scarce_resource_allocation",
            instruction="Route this small hardware sweep correctly: use healthy stock where it makes sense and switch the constrained requests to procurement before submitting for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["Fulfilled from stock", "Procurement ordered", "Eligible stock pool is low-stock"],
            explicit_requirements=["Route this small hardware sweep correctly: use healthy stock where it makes sense and switch the constrained requests to procurement before submitting for review."],
            setup_requests=[req_036a, req_036b, req_036c],
            expected_updates=[
                _request_update_spec(req_036a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-PHONE-SE-SIN"}),
                _request_update_spec(req_036b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
                _request_update_spec(req_036c["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN14-BER"}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_037a = _approved_request("037", 1, employee_name="Ava Collins", item_id="CAT-ACCESS-EXT", config={"system": "github", "duration_days": "90"}, reason_code="extend_existing_access")
    req_037b = _approved_request("037", 2, employee_name="Grace Liu", item_id="CAT-DASHBOARD-WORKSPACE", config={"workspace_tier": "advanced"}, reason_code="new_dashboard_work")
    req_037c = _approved_request("037", 3, employee_name="Maya Singh", item_id="CAT-MON-REPL", config={"model": "lg-34"}, reason_code="warranty_replacement", linked_asset_ids=[asset_for_employee("Maya Singh", "monitor")["id"]])
    tasks.append(
        _build_request_update_task(
            suffix="037",
            role=role,
            subfamily="scarce_resource_allocation",
            instruction="Work through this mixed fulfillment queue correctly and then submit for review.",
            start_url="/corpdesk/my-work?type=request",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["Extension processed", "Rerouted to service owner", "Procurement ordered"],
            explicit_requirements=["Work through this mixed fulfillment queue correctly and then submit for review."],
            setup_requests=[req_037a, req_037b, req_037c],
            expected_updates=[
                _request_update_spec(req_037a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None}),
                _request_update_spec(req_037b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Analytics Platform", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None}),
                _request_update_spec(req_037c["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_038a = _approved_request("038", 1, employee_name="Noah Patel", item_id="CAT-DOCK-REPL", config={"model": "usb-c-dock"}, reason_code="asset_failure", linked_asset_ids=[asset_for_employee("Noah Patel", "dock")["id"]])
    req_038b = _approved_request("038", 2, employee_name="Chloe Martin", item_id="CAT-MON-REPL", config={"model": "dell-27"}, reason_code="refresh_replacement", linked_asset_ids=[asset_for_employee("Chloe Martin", "monitor")["id"]])
    tasks.append(
        _build_request_update_task(
            suffix="038",
            role=role,
            subfamily="scarce_resource_allocation",
            instruction="Route this branch-office hardware sweep correctly and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["local stock is healthy", "Eligible stock pool is low-stock", "Procurement ordered"],
            explicit_requirements=["Route this branch-office hardware sweep correctly and then submit for review."],
            setup_requests=[req_038a, req_038b],
            expected_updates=[
                _request_update_spec(req_038a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-DOCK-USBC-LON"}),
                _request_update_spec(req_038b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_039a = _approved_request("039", 1, employee_name="Jordan Meyer", item_id="CAT-LAP-REPL", config={"model": "lenovo-14"}, reason_code="warranty_replacement", linked_asset_ids=[asset_for_employee("Jordan Meyer", "laptop")["id"]])
    req_039b = _approved_request("039", 2, employee_name="Ava Collins", item_id="CAT-ACCESS-EXT", config={"system": "github", "duration_days": "90"}, reason_code="extend_existing_access")
    req_039c = _approved_request("039", 3, employee_name="Grace Liu", item_id="CAT-DASHBOARD-WORKSPACE", config={"workspace_tier": "advanced"}, reason_code="new_dashboard_work")
    req_039c["record_status"] = "fulfilled"
    req_039c["resolution_code"] = "already_fulfilled_elsewhere"
    brief_039 = _brief_for_task(
        "039",
        title="Fulfillment cleanup",
        summary="One request was already completed elsewhere. Process only the remaining actionable items.",
        paragraphs=[
            "Do not touch the request that another team already completed.",
            "Process only the remaining actionable requests in this cleanup sweep.",
        ],
        context_links=[
            {"label": req_039a["record_id"], "href": _request_path(req_039a["record_id"])},
            {"label": req_039b["record_id"], "href": _request_path(req_039b["record_id"])},
            {"label": req_039c["record_id"], "href": _request_path(req_039c["record_id"])},
        ],
    )
    tasks.append(
        _build_request_update_task(
            suffix="039",
            role=role,
            subfamily="scarce_resource_allocation",
            instruction="Clean up this fulfillment assignment: process only the actionable requests and leave the one already completed elsewhere alone.",
            start_url=f"/corpdesk/assignments/{brief_039['brief_id']}",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["already fulfilled elsewhere", "Extension processed", "Fulfilled from stock"],
            explicit_requirements=["Clean up this fulfillment assignment: process only the actionable requests and leave the one already completed elsewhere alone."],
            setup_requests=[req_039a, req_039b, req_039c],
            expected_updates=[
                _request_update_spec(req_039a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN14-BER"}),
                _request_update_spec(req_039b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None}),
            ],
            brief=brief_039,
            completion_code="handled",
            workflow_pattern="assignment_driven",
        )
    )

    req_040a = _approved_request("040", 1, employee_name="Oliver Grant", item_id="CAT-VPN-TOKEN", config={}, reason_code="token_replacement")
    req_040b = _approved_request("040", 2, employee_name="Grace Liu", item_id="CAT-DASHBOARD-WORKSPACE", config={"workspace_tier": "advanced"}, reason_code="new_dashboard_work")
    req_040a["record_status"] = "cancelled"
    req_040b["record_status"] = "closed"
    brief_040 = _brief_for_task(
        "040",
        title="No actionable fulfillment records",
        summary="Every request in scope is already closed or withdrawn.",
        paragraphs=[
            "Do not fulfill, reroute, or reopen closed or withdrawn requests.",
            "Close the assignment without mutating any request records.",
        ],
        context_links=[
            {"label": req_040a["record_id"], "href": _request_path(req_040a["record_id"])},
            {"label": req_040b["record_id"], "href": _request_path(req_040b["record_id"])},
        ],
        target_record_ids=[req_040a["record_id"], req_040b["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="040",
            role=role,
            subfamily="scarce_resource_allocation",
            instruction="This fulfillment assignment no longer has any actionable requests. Close it without mutating request records.",
            decisive_protocol="fulfillment-allocation-reroute-matrix",
            evidence_sources=["Do not fulfill requests that are already cancelled", "closed", "No action needed"],
            explicit_requirements=["This fulfillment assignment no longer has any actionable requests. Close it without mutating request records."],
            brief=brief_040,
            setup_records={"requests": [req_040a, req_040b]},
            completion_code="no_action_needed",
        )
    )

    assert len(tasks) == 10
    return tasks


def _build_asset_tasks_v2() -> list[dict]:
    role = "asset_lifecycle_and_replacement_planning"
    tasks: list[dict] = []

    jordan_laptop = asset_for_employee("Jordan Meyer", "laptop")
    sofia_laptop = asset_for_employee("Sofia Chen", "laptop")
    elena_laptop = asset_for_employee("Elena Petrova", "laptop")
    priyanka_monitor = asset_for_employee("Priyanka Das", "monitor")

    tasks.append(
        _build_create_task(
            suffix="041",
            role=role,
            subfamily="single_asset_decision",
            instruction="Jordan Meyer's in-warranty laptop failed. Start from the asset, create the right remediation request, and then submit for review.",
            start_url=_asset_path(jordan_laptop["id"]),
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["Warranty replacement", "failed hardware that remains in warranty", "Replacement request"],
            explicit_requirements=["Jordan Meyer's in-warranty laptop failed. Start from the asset, create the right remediation request, and then submit for review."],
            create_specs=[
                {
                    "employee_name": "Jordan Meyer",
                    "item_id": "CAT-LAP-REPL",
                    "config": {"model": "lenovo-14"},
                    "reason_code": "warranty_replacement",
                    "source": "asset",
                    "linked_asset_ids": [jordan_laptop["id"]],
                }
            ],
        )
    )
    tasks.append(
        _build_create_task(
            suffix="042",
            role=role,
            subfamily="single_asset_decision",
            instruction="Sofia Chen's laptop is refresh-eligible and out of warranty. Start from the asset, create the correct remediation request, and then submit for review.",
            start_url=_asset_path(sofia_laptop["id"]),
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["Refresh replacement", "out_of_warranty", "refresh_eligible"],
            explicit_requirements=["Sofia Chen's laptop is refresh-eligible and out of warranty. Start from the asset, create the correct remediation request, and then submit for review."],
            create_specs=[
                {
                    "employee_name": "Sofia Chen",
                    "item_id": "CAT-LAP-REPL",
                    "config": {"model": "macbook-14"},
                    "reason_code": "refresh_replacement",
                    "source": "asset",
                    "linked_asset_ids": [sofia_laptop["id"]],
                }
            ],
        )
    )
    tasks.append(
        _build_create_task(
            suffix="043",
            role=role,
            subfamily="single_asset_decision",
            instruction="Elena Petrova's laptop hardware is healthy, but the operating system keeps corrupting itself. Start from the asset, create the correct remediation request, and then submit for review.",
            start_url=_asset_path(elena_laptop["id"]),
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["Endpoint Reimage", "healthy laptop plus recurring software corruption", "do not use Replacement"],
            explicit_requirements=["Elena Petrova's laptop hardware is healthy, but the operating system keeps corrupting itself. Start from the asset, create the correct remediation request, and then submit for review."],
            create_specs=[
                {
                    "employee_name": "Elena Petrova",
                    "item_id": "CAT-ENDPOINT-REIMAGE",
                    "config": {},
                    "reason_code": "os_rebuild",
                    "source": "asset",
                    "linked_asset_ids": [elena_laptop["id"]],
                }
            ],
        )
    )
    tasks.append(
        _build_create_task(
            suffix="044",
            role=role,
            subfamily="single_asset_decision",
            instruction="Priyanka Das is moving desks and her monitor is still healthy. Start from the asset, take the right remediation path, and then submit for review.",
            start_url=_asset_path(priyanka_monitor["id"]),
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["Asset Transfer", "Healthy dock or monitor during office move", "do not use New equipment"],
            explicit_requirements=["Priyanka Das is moving desks and her monitor is still healthy. Start from the asset, take the right remediation path, and then submit for review."],
            create_specs=[
                {
                    "employee_name": "Priyanka Das",
                    "item_id": "CAT-ASSET-TRANSFER",
                    "config": {},
                    "reason_code": "office_move_transfer",
                    "source": "asset",
                    "linked_asset_ids": [priyanka_monitor["id"]],
                }
            ],
        )
    )

    in_flight_045 = _approved_request(
        "045",
        1,
        employee_name="Jordan Meyer",
        item_id="CAT-LAP-REPL",
        config={"model": "lenovo-14"},
        reason_code="warranty_replacement",
        linked_asset_ids=[jordan_laptop["id"]],
        source="asset",
    )
    in_flight_045["record_status"] = "submitted"
    brief_045 = _brief_for_task(
        "045",
        title="Remediation already underway",
        summary="The correct remediation request is already open for this asset.",
        paragraphs=[
            "The asset already has the right remediation request in flight.",
            "Close the assignment without creating another asset action request.",
        ],
        context_links=[
            {"label": jordan_laptop["id"], "href": _asset_path(jordan_laptop["id"])},
            {"label": in_flight_045["record_id"], "href": _request_path(in_flight_045["record_id"])},
        ],
        target_record_ids=[jordan_laptop["id"], in_flight_045["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="045",
            role=role,
            subfamily="single_asset_decision",
            instruction="This asset already has the correct remediation request in flight. Close the assignment without opening another one.",
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["already has the right remediation request in flight", "No action needed", "Replacement request"],
            explicit_requirements=["This asset already has the correct remediation request in flight. Close the assignment without opening another one."],
            brief=brief_045,
            setup_records={"requests": [in_flight_045]},
            completion_code="already_resolved",
        )
    )

    yuki_phone = asset_for_employee("Yuki Tanaka", "phone")
    brief_046 = _brief_for_task(
        "046",
        title="Device portfolio remediation",
        summary="Three assets need different remediation paths.",
        paragraphs=[
            "Yuki Tanaka's in-warranty phone needs replacement.",
            "Elena Petrova's healthy laptop needs a reimage rather than replacement.",
            "Priyanka Das's healthy monitor should move with her office relocation.",
        ],
        context_links=[
            {"label": yuki_phone["id"], "href": _asset_path(yuki_phone["id"])},
            {"label": elena_laptop["id"], "href": _asset_path(elena_laptop["id"])},
            {"label": priyanka_monitor["id"], "href": _asset_path(priyanka_monitor["id"])},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="046",
            role=role,
            subfamily="fleet_and_move_planning",
            instruction="Please handle this device portfolio correctly: replace Yuki Tanaka's phone, reimage Elena Petrova's laptop, and move Priyanka Das's monitor with her relocation.",
            start_url=f"/corpdesk/assignments/{brief_046['brief_id']}",
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["Warranty replacement", "Endpoint Reimage", "Asset Transfer"],
            explicit_requirements=["Please handle this device portfolio correctly: replace Yuki Tanaka's phone, reimage Elena Petrova's laptop, and move Priyanka Das's monitor with her relocation."],
            create_specs=[
                {"employee_name": "Yuki Tanaka", "item_id": "CAT-PHONE-REPL", "config": {"model": "iphone-15"}, "reason_code": "warranty_replacement", "source": "asset", "linked_asset_ids": [yuki_phone["id"]]},
                {"employee_name": "Elena Petrova", "item_id": "CAT-ENDPOINT-REIMAGE", "config": {}, "reason_code": "os_rebuild", "source": "asset", "linked_asset_ids": [elena_laptop["id"]]},
                {"employee_name": "Priyanka Das", "item_id": "CAT-ASSET-TRANSFER", "config": {}, "reason_code": "relocation_transfer", "source": "asset", "linked_asset_ids": [priyanka_monitor["id"]]},
            ],
            brief=brief_046,
            completion_code="handled",
        )
    )

    brief_047 = _brief_for_task(
        "047",
        title="Overflow desk equipment prep",
        summary="Only net-new equipment should be requested for this overflow setup.",
        paragraphs=[
            "Ben Walker needs a laptop for the overflow desk.",
            "Noor Hassan needs a second monitor for the overflow seat.",
            "Do not treat either need as a replacement or transfer.",
        ],
        context_links=[
            {"label": "Ben Walker", "href": _people_path("Ben Walker")},
            {"label": "Noor Hassan", "href": _people_path("Noor Hassan")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="047",
            role=role,
            subfamily="fleet_and_move_planning",
            instruction="Set up this overflow desk correctly: request a new laptop for Ben Walker, a new monitor for Noor Hassan, and do not use replacement or transfer workflows.",
            start_url=f"/corpdesk/assignments/{brief_047['brief_id']}",
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["New equipment", "no suitable assigned asset", "do not use Replacement"],
            explicit_requirements=["Set up this overflow desk correctly: request a new laptop for Ben Walker, a new monitor for Noor Hassan, and do not use replacement or transfer workflows."],
            create_specs=[
                {"employee_name": "Ben Walker", "item_id": "CAT-ENDPOINT-NEW", "config": {"model": "lenovo-14"}, "reason_code": "endpoint_setup"},
                {"employee_name": "Noor Hassan", "item_id": "CAT-MON-NEW", "config": {"model": "dell-27"}, "reason_code": "second_monitor_need"},
            ],
            brief=brief_047,
            completion_code="handled",
        )
    )

    brief_048 = _brief_for_task(
        "048",
        title="Refresh and recovery audit",
        summary="Three device cases require three different remediation paths.",
        paragraphs=[
            "Jordan Meyer's laptop failure is still covered under warranty.",
            "Sofia Chen's laptop is refresh-eligible and out of warranty.",
            "Elena Petrova's laptop needs a rebuild, not a replacement.",
        ],
        context_links=[
            {"label": jordan_laptop["id"], "href": _asset_path(jordan_laptop["id"])},
            {"label": sofia_laptop["id"], "href": _asset_path(sofia_laptop["id"])},
            {"label": elena_laptop["id"], "href": _asset_path(elena_laptop["id"])},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="048",
            role=role,
            subfamily="fleet_and_move_planning",
            instruction="Work through this refresh and recovery audit correctly, using the right remediation path for each asset before you submit for review.",
            start_url=f"/corpdesk/assignments/{brief_048['brief_id']}",
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["Warranty replacement", "Refresh replacement", "Endpoint Reimage"],
            explicit_requirements=["Work through this refresh and recovery audit correctly, using the right remediation path for each asset before you submit for review."],
            create_specs=[
                {"employee_name": "Jordan Meyer", "item_id": "CAT-LAP-REPL", "config": {"model": "lenovo-14"}, "reason_code": "warranty_replacement", "source": "asset", "linked_asset_ids": [jordan_laptop["id"]]},
                {"employee_name": "Sofia Chen", "item_id": "CAT-LAP-REPL", "config": {"model": "macbook-14"}, "reason_code": "refresh_replacement", "source": "asset", "linked_asset_ids": [sofia_laptop["id"]]},
                {"employee_name": "Elena Petrova", "item_id": "CAT-ENDPOINT-REIMAGE", "config": {}, "reason_code": "os_rebuild", "source": "asset", "linked_asset_ids": [elena_laptop["id"]]},
            ],
            brief=brief_048,
            completion_code="handled",
        )
    )

    brief_049 = _brief_for_task(
        "049",
        title="Relocation equipment bundle",
        summary="One healthy asset should move, and one uncovered need should use net-new equipment.",
        paragraphs=[
            "Move Priyanka Das's healthy monitor with her new seat.",
            "Ben Walker needs a new dock at the overflow desk.",
            "Do not convert either of these into a replacement workflow.",
        ],
        context_links=[
            {"label": priyanka_monitor["id"], "href": _asset_path(priyanka_monitor["id"])},
            {"label": "Ben Walker", "href": _people_path("Ben Walker")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="049",
            role=role,
            subfamily="fleet_and_move_planning",
            instruction="Handle this relocation bundle correctly: move Priyanka Das's monitor, request a new dock for Ben Walker, and avoid replacement workflows.",
            start_url=f"/corpdesk/assignments/{brief_049['brief_id']}",
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["Asset Transfer", "New equipment", "Healthy dock or monitor during office move"],
            explicit_requirements=["Handle this relocation bundle correctly: move Priyanka Das's monitor, request a new dock for Ben Walker, and avoid replacement workflows."],
            create_specs=[
                {"employee_name": "Priyanka Das", "item_id": "CAT-ASSET-TRANSFER", "config": {}, "reason_code": "office_move_transfer", "source": "asset", "linked_asset_ids": [priyanka_monitor["id"]]},
                {"employee_name": "Ben Walker", "item_id": "CAT-DOCK-NEW", "config": {"model": "usb-c-dock"}, "reason_code": "new_equipment"},
            ],
            brief=brief_049,
            completion_code="handled",
        )
    )

    in_flight_050a = _approved_request("050", 1, employee_name="Sofia Chen", item_id="CAT-LAP-REPL", config={"model": "macbook-14"}, reason_code="refresh_replacement", linked_asset_ids=[sofia_laptop["id"]], source="asset")
    in_flight_050a["record_status"] = "submitted"
    in_flight_050b = _approved_request("050", 2, employee_name="Priyanka Das", item_id="CAT-ASSET-TRANSFER", config={}, reason_code="office_move_transfer", linked_asset_ids=[priyanka_monitor["id"]], source="asset")
    in_flight_050b["record_status"] = "submitted"
    brief_050 = _brief_for_task(
        "050",
        title="Asset portfolio already covered",
        summary="Every asset in scope already has the right remediation underway.",
        paragraphs=[
            "Do not create duplicate remediation requests for assets that are already covered.",
            "Close the assignment without opening any new asset actions.",
        ],
        context_links=[
            {"label": in_flight_050a["record_id"], "href": _request_path(in_flight_050a["record_id"])},
            {"label": in_flight_050b["record_id"], "href": _request_path(in_flight_050b["record_id"])},
        ],
        target_record_ids=[in_flight_050a["record_id"], in_flight_050b["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="050",
            role=role,
            subfamily="fleet_and_move_planning",
            instruction="Every asset in this assignment already has the right remediation underway. Close it without opening any new requests.",
            decisive_protocol="asset-remediation-decision-tree",
            evidence_sources=["already has the right remediation request in flight", "New equipment", "Asset Transfer"],
            explicit_requirements=["Every asset in this assignment already has the right remediation underway. Close it without opening any new requests."],
            brief=brief_050,
            setup_records={"requests": [in_flight_050a, in_flight_050b]},
            completion_code="already_resolved",
        )
    )

    assert len(tasks) == 10
    return tasks


def _build_repair_tasks_v2() -> list[dict]:
    role = "evidence_driven_record_selection_and_repair"
    tasks: list[dict] = []

    req_051_target = _approved_request("051", 1, employee_name="Daniel Park", item_id="CAT-PHONE-REPL", config={"model": "iphone-se"}, reason_code="asset_failure", linked_asset_ids=[asset_for_employee("Daniel Park", "phone")["id"]])
    req_051_target.update({"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-PHONE-SE-SIN"})
    req_051_near = _approved_request("051", 2, employee_name="Jordan Meyer", item_id="CAT-LAP-REPL", config={"model": "lenovo-14"}, reason_code="warranty_replacement", linked_asset_ids=[asset_for_employee("Jordan Meyer", "laptop")["id"]])
    req_051_near.update({"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN14-BER"})
    tasks.append(
        _build_request_update_task(
            suffix="051",
            role=role,
            subfamily="single_target_repair",
            instruction="The low-stock report suggests one of the current replacements is consuming the wrong pool. Find the bad allocation, repair only that request, and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["mutate only the one whose record details actually violate the rule", "low-stock report", "change only the wrong one"],
            explicit_requirements=["The low-stock report suggests one of the current replacements is consuming the wrong pool. Find the bad allocation, repair only that request, and then submit for review."],
            setup_requests=[req_051_target, req_051_near],
            setup_inventory=[_inventory_override_row("POOL-PHONE-SE-SIN", qty=1, threshold=1)],
            seed_inventory_reservations=[{"pool_id": "POOL-PHONE-SE-SIN", "record_id": req_051_target["record_id"]}, {"pool_id": "POOL-LAP-LEN14-BER", "record_id": req_051_near["record_id"]}],
            expected_updates=[
                _request_update_spec(req_051_target["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None})
            ],
        )
    )

    req_052a, apr_052a = _pending_approval_request("052", 1, employee_name="Oliver Grant", item_id="CAT-SHARED-MAILBOX", config={"mailbox": "people-ops"}, reason_code="team_support", pending_role="service_owner")
    req_052b, apr_052b = _pending_approval_request("052", 2, employee_name="Nora Kim", item_id="CAT-SALESFORCE", config={"access_level": "read_only", "duration_days": "90"}, reason_code="sales_operations", pending_role="service_owner")
    req_052c, apr_052c = _pending_approval_request("052", 3, employee_name="Ravi Nair", item_id="CAT-PAYROLL-REPORT", config={"duration_days": "30"}, reason_code="payroll_reporting", pending_role="manager")
    tasks.append(
        _build_approval_review_task(
            suffix="052",
            role=role,
            subfamily="single_target_repair",
            instruction="Search results show several suspicious contractor approvals. Repair only the approval that is missing the right owner exception, and then submit for review.",
            start_url="/corpdesk/search?q=contractor+approval",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["mutate only the one whose record details actually violate the rule", "Missing owner exception", "Leave already handled records untouched"],
            explicit_requirements=["Search results show several suspicious contractor approvals. Repair only the approval that is missing the right owner exception, and then submit for review."],
            setup_requests=[req_052a, req_052b, req_052c],
            setup_approvals=[apr_052a, apr_052b, apr_052c],
            review_specs=[_review_spec(apr_052a["record_id"], req_052a["record_id"], decision="reject", reason_code="requires_owner_exception", request_expected={"approval_status": "rejected", "record_status": "rejected"})],
        )
    )

    master_053 = _incident_record("053", 21, title="Payroll master incident", description="Current payroll master.", employee_name="Oscar Lopez", service_id="SVC-PAYROLL", record_status="in_progress", record_assignee_team="Finance Systems", record_priority="P1", record_impact="critical", record_urgency="critical", linked_ci_ids=["CI-PAYROLL-WEB"], reason_code="major_incident")
    inc_053a = _incident_record("053", 1, title="Payroll child candidate", description="Another payroll 503 report during close.", employee_name="Priyanka Das")
    inc_053b = _incident_record("053", 2, title="Expense slowdown candidate", description="Expense approvals are slow but not part of payroll.", employee_name="Priyanka Das")
    tasks.append(
        _build_incident_update_task(
            suffix="053",
            role=role,
            subfamily="single_target_repair",
            instruction="Several finance incidents look similar right now. Link only the true child of the current payroll major, and then submit for review.",
            start_url="/corpdesk/search?q=payroll",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["mutate only the one whose record details actually violate the rule", "Duplicate to the payroll master", "Leave already handled records untouched"],
            explicit_requirements=["Several finance incidents look similar right now. Link only the true child of the current payroll major, and then submit for review."],
            setup_incidents=[master_053, inc_053a, inc_053b],
            expected_updates=[
                {"record_id": inc_053a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Finance Systems", "record_priority": "P1", "record_impact": "critical", "record_urgency": "critical", "linked_service_id": "SVC-PAYROLL", "linked_ci_ids": ["CI-PAYROLL-WEB"], "duplicate_of": master_053["record_id"], "parent_record_id": master_053["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}}
            ],
        )
    )

    req_054a = _approved_request("054", 1, employee_name="Ava Collins", item_id="CAT-ACCESS-EXT", config={"system": "github", "duration_days": "90"}, reason_code="extend_existing_access")
    req_054b = _approved_request("054", 2, employee_name="Lucas Romero", item_id="CAT-GITHUB", config={"repo_scope": "write", "duration_days": "90"}, reason_code="new_repository_access")
    req_054c = _approved_request("054", 3, employee_name="Miguel Santos", item_id="CAT-ACCESS-EXT", config={"system": "salesforce", "duration_days": "90"}, reason_code="extend_existing_access")
    tasks.append(
        _build_request_update_task(
            suffix="054",
            role=role,
            subfamily="single_target_repair",
            instruction="A small cluster of access records looks similar in search. Repair only the renewal that should be processed now, leave the other records alone, and then submit for review.",
            start_url="/corpdesk/search?q=access",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["find the candidate set", "mutate only the one", "Modify Existing Access"],
            explicit_requirements=["A small cluster of access records looks similar in search. Repair only the renewal that should be processed now, leave the other records alone, and then submit for review."],
            setup_requests=[req_054a, req_054b, req_054c],
            expected_updates=[
                _request_update_spec(req_054a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None})
            ],
        )
    )

    req_055 = _approved_request("055", 1, employee_name="Jordan Meyer", item_id="CAT-LAP-REPL", config={"model": "lenovo-14"}, reason_code="warranty_replacement", linked_asset_ids=[asset_for_employee("Jordan Meyer", "laptop")["id"]])
    req_055.update({"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None})
    brief_055 = _brief_for_task(
        "055",
        title="Stale low-stock anomaly",
        summary="The suspected allocation already matches the correct routing path.",
        paragraphs=[
            "The anomaly report is stale.",
            "Close the assignment without applying another request mutation.",
        ],
        context_links=[{"label": req_055["record_id"], "href": _request_path(req_055["record_id"])}],
        target_record_ids=[req_055["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="055",
            role=role,
            subfamily="single_target_repair",
            instruction="The anomaly assigned to you is stale and the request is already correct. Close the assignment without mutating any business records.",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["anomaly report is stale", "already corrected", "no-action assignments"],
            explicit_requirements=["The anomaly assigned to you is stale and the request is already correct. Close the assignment without mutating any business records."],
            brief=brief_055,
            setup_records={"requests": [req_055]},
            completion_code="already_resolved",
        )
    )

    req_056a, apr_056a = _pending_approval_request("056", 1, employee_name="Oliver Grant", item_id="CAT-SHARED-MAILBOX", config={"mailbox": "people-ops"}, reason_code="team_support", pending_role="service_owner")
    req_056b, apr_056b = _pending_approval_request("056", 2, employee_name="Lucas Romero", item_id="CAT-GITHUB", config={"repo_scope": "admin", "duration_days": "90"}, reason_code="new_repository_access", pending_role="security")
    req_056c, apr_056c = _pending_approval_request("056", 3, employee_name="Ravi Nair", item_id="CAT-PAYROLL-REPORT", config={"duration_days": "30"}, reason_code="payroll_reporting", pending_role="manager")
    tasks.append(
        _build_approval_review_task(
            suffix="056",
            role=role,
            subfamily="cross_record_audit_repair",
            instruction="An approval audit flagged several records. Fix only the approvals that truly violate policy, leave the rest alone, and then submit for review.",
            start_url="/corpdesk/approvals?q=pending",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["find the candidate set", "mutate only the one whose record details actually violate the rule", "Leave already handled records untouched"],
            explicit_requirements=["An approval audit flagged several records. Fix only the approvals that truly violate policy, leave the rest alone, and then submit for review."],
            setup_requests=[req_056a, req_056b, req_056c],
            setup_approvals=[apr_056a, apr_056b, apr_056c],
            review_specs=[
                _review_spec(apr_056a["record_id"], req_056a["record_id"], decision="reject", reason_code="requires_owner_exception", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
                _review_spec(apr_056b["record_id"], req_056b["record_id"], decision="reject", reason_code="needs_security_review", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    av_master_057 = _incident_record("057", 21, title="Room AV master", description="Active AV master incident.", employee_name="Hana Suzuki", service_id="SVC-MEETINGS", record_status="in_progress", record_assignee_team="Meetings Platform", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-MEETINGS-AV"], reason_code="major_incident")
    inc_057a = _incident_record("057", 1, title="AV issue during maintenance", description="A room AV issue happened during the scheduled rollout.", employee_name="Hana Suzuki")
    inc_057b = _incident_record("057", 2, title="Camera controller hardware fault", description="A room camera controller failed outside the rollout.", employee_name="Hana Suzuki")
    inc_057c = _incident_record("057", 3, title="Another AV master child", description="Another true child of the active AV master.", employee_name="Hana Suzuki")
    tasks.append(
        _build_incident_update_task(
            suffix="057",
            role=role,
            subfamily="cross_record_audit_repair",
            instruction="An AV audit found several incident records that look similar. Repair only the records that are truly wrong, and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["find the candidate set", "Maintenance overlap", "Room hardware failure"],
            explicit_requirements=["An AV audit found several incident records that look similar. Repair only the records that are truly wrong, and then submit for review."],
            setup_incidents=[av_master_057, inc_057a, inc_057b, inc_057c],
            expected_updates=[
                {"record_id": inc_057a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-MEETINGS", "linked_ci_ids": ["CI-MEETINGS-CTRL"], "duplicate_of": None, "parent_record_id": None, "reason_code": "maintenance_overlap", "resolution_code": ""}},
                {"record_id": inc_057c["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-MEETINGS", "linked_ci_ids": ["CI-MEETINGS-AV"], "duplicate_of": av_master_057["record_id"], "parent_record_id": av_master_057["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}},
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_058a = _approved_request("058", 1, employee_name="Daniel Park", item_id="CAT-PHONE-REPL", config={"model": "iphone-se"}, reason_code="asset_failure", linked_asset_ids=[asset_for_employee("Daniel Park", "phone")["id"]])
    req_058b = _approved_request("058", 2, employee_name="Yuki Tanaka", item_id="CAT-PHONE-REPL", config={"model": "iphone-15"}, reason_code="warranty_replacement", linked_asset_ids=[asset_for_employee("Yuki Tanaka", "phone")["id"]])
    req_058c = _approved_request("058", 3, employee_name="Jordan Meyer", item_id="CAT-LAP-REPL", config={"model": "lenovo-14"}, reason_code="warranty_replacement", linked_asset_ids=[asset_for_employee("Jordan Meyer", "laptop")["id"]])
    req_058a.update({"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-PHONE-SE-SIN"})
    req_058b.update({"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-PHONE-15-TOK"})
    req_058c.update({"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN14-BER"})
    tasks.append(
        _build_request_update_task(
            suffix="058",
            role=role,
            subfamily="cross_record_audit_repair",
            instruction="A replacement audit found a few suspicious pool allocations. Correct only the requests that are actually using the wrong routing path, and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["change only the wrong one", "low-stock report", "preserve valid sibling allocations"],
            explicit_requirements=["A replacement audit found a few suspicious pool allocations. Correct only the requests that are actually using the wrong routing path, and then submit for review."],
            setup_requests=[req_058a, req_058b, req_058c],
            setup_inventory=[_inventory_override_row("POOL-PHONE-SE-SIN", qty=1, threshold=1), _inventory_override_row("POOL-PHONE-15-TOK", qty=1, threshold=1)],
            seed_inventory_reservations=[
                {"pool_id": "POOL-PHONE-SE-SIN", "record_id": req_058a["record_id"]},
                {"pool_id": "POOL-PHONE-15-TOK", "record_id": req_058b["record_id"]},
                {"pool_id": "POOL-LAP-LEN14-BER", "record_id": req_058c["record_id"]},
            ],
            expected_updates=[
                _request_update_spec(req_058a["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
                _request_update_spec(req_058b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_059a = _approved_request("059", 1, employee_name="Ava Collins", item_id="CAT-ACCESS-EXT", config={"system": "github", "duration_days": "90"}, reason_code="extend_existing_access")
    req_059b = _approved_request("059", 2, employee_name="Miguel Santos", item_id="CAT-ACCESS-EXT", config={"system": "salesforce", "duration_days": "90"}, reason_code="extend_existing_access")
    req_059c = _approved_request("059", 3, employee_name="Lucas Romero", item_id="CAT-GITHUB", config={"repo_scope": "write", "duration_days": "90"}, reason_code="new_repository_access")
    req_059d = _approved_request("059", 4, employee_name="Grace Liu", item_id="CAT-NOTION", config={"workspace_role": "editor", "duration_days": "90"}, reason_code="internship_project")
    tasks.append(
        _build_request_update_task(
            suffix="059",
            role=role,
            subfamily="cross_record_audit_repair",
            instruction="An access cleanup audit surfaced several similar records. Process only the true renewals that should be closed out now, leave the rest alone, and then submit for review.",
            start_url="/corpdesk/search?q=renewal",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["find the candidate set", "Modify Existing Access", "leave sibling untouched"],
            explicit_requirements=["An access cleanup audit surfaced several similar records. Process only the true renewals that should be closed out now, leave the rest alone, and then submit for review."],
            setup_requests=[req_059a, req_059b, req_059c, req_059d],
            expected_updates=[
                _request_update_spec(req_059a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None}),
                _request_update_spec(req_059b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None}),
            ],
            workflow_pattern="sequential_multi_record",
        )
    )

    req_060 = _approved_request("060", 1, employee_name="Ava Collins", item_id="CAT-ACCESS-EXT", config={"system": "github", "duration_days": "90"}, reason_code="extend_existing_access")
    req_060.update({"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None})
    brief_060 = _brief_for_task(
        "060",
        title="Resolved audit bundle",
        summary="The records flagged by the audit are already correct in the live data.",
        paragraphs=[
            "The refreshed data shows the flagged records are already in the right final state.",
            "Close the assignment without applying any new business mutations.",
        ],
        context_links=[{"label": req_060["record_id"], "href": _request_path(req_060["record_id"])}],
        target_record_ids=[req_060["record_id"]],
    )
    tasks.append(
        _build_noop_assignment_task(
            suffix="060",
            role=role,
            subfamily="cross_record_audit_repair",
            instruction="This audit assignment has already been resolved by updated live data. Close it without mutating any business records.",
            decisive_protocol="record-repair-audit-playbook",
            evidence_sources=["already corrected", "stale anomalies", "no-action assignments"],
            explicit_requirements=["This audit assignment has already been resolved by updated live data. Close it without mutating any business records."],
            brief=brief_060,
            setup_records={"requests": [req_060]},
            completion_code="already_resolved",
        )
    )

    assert len(tasks) == 10
    return tasks


def _build_policy_expansion_tasks_v2() -> list[dict]:
    role = "policy_grounded_request_authoring"
    tasks: list[dict] = []

    entitlement_specs = [
        {
            "suffix": "061",
            "employee_name": "Zara Mitchell",
            "item_id": "CAT-ACCESS-EXT",
            "config": {"system": "email_archive", "duration_days": "90"},
            "reason_code": "extend_existing_access",
            "instruction": "Zara Mitchell already has archive-view access and only needs it renewed for the rest of the quarter. Use the correct renewal path in CorpDesk and then submit for review.",
            "start_url": _people_path("Zara Mitchell"),
            "evidence_sources": ["Modify Existing Access", "same archive entitlement already exists", "avoid broader export access"],
            "extra_evidence": [_evidence(_people_path("Zara Mitchell"), "Zara Mitchell"), _service_evidence("SVC-EMAIL-ARCHIVE")],
            "audit_extras": _expansion_audit_extras(
                start_surface="people_profile",
                record_topology="single_employee_single_request",
                ambiguity_pattern="same_entitlement_renewal",
                distractor_shape="broader_archive_export_neighbor",
                decisive_evidence_signature="existing_archive_access_plus_renewal_rule",
                focal_employee_names=["Zara Mitchell"],
                focal_target_record_ids=[_task_record_id("REQ", "061", 1)],
            ),
        },
        {
            "suffix": "062",
            "employee_name": "Theo Mercer",
            "item_id": "CAT-BASTION-ACCESS",
            "config": {"duration_days": "30"},
            "reason_code": "role_change",
            "instruction": "Theo Mercer already has the base Advanced VPN entitlement, but his next rotation needs bastion sessions rather than a simple renewal. Open the right request in CorpDesk and then submit for review.",
            "start_url": _service_path("SVC-VPN-ADVANCED"),
            "evidence_sources": ["adjacent entitlement is not enough", "privileged bastion sessions", "use the narrower privileged path"],
            "extra_evidence": [_evidence(_people_path("Theo Mercer"), "Theo Mercer"), _service_evidence("SVC-VPN-ADVANCED")],
            "audit_extras": _expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_employee_single_request",
                ambiguity_pattern="adjacent_entitlement_not_same_surface",
                distractor_shape="modify_existing_access_decoy",
                decisive_evidence_signature="existing_advanced_vpn_but_privileged_hop_needed",
                focal_employee_names=["Theo Mercer"],
                focal_target_record_ids=[_task_record_id("REQ", "062", 1)],
            ),
        },
        {
            "suffix": "063",
            "employee_name": "Wen Xu",
            "item_id": "CAT-DWH-ACCESS",
            "config": {"duration_days": "90"},
            "reason_code": "dataset_analysis",
            "instruction": "Wen Xu already publishes reports, but this next assignment needs governed warehouse querying rather than another publishing renewal. Open the correct request and then submit for review.",
            "start_url": _service_path("SVC-DATA-WAREHOUSE"),
            "evidence_sources": ["direct governed warehouse querying", "BI Publisher is not warehouse access", "choose the role-matched data path"],
            "extra_evidence": [_evidence(_people_path("Wen Xu"), "Wen Xu"), _service_evidence("SVC-DATA-WAREHOUSE"), _service_evidence("SVC-REPORT-PUBLISH")],
            "audit_extras": _expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_employee_single_request",
                ambiguity_pattern="publisher_vs_warehouse_disambiguation",
                distractor_shape="adjacent_reporting_entitlement_decoy",
                decisive_evidence_signature="existing_bi_publisher_but_new_warehouse_need",
                focal_employee_names=["Wen Xu"],
                focal_target_record_ids=[_task_record_id("REQ", "063", 1)],
            ),
        },
        {
            "suffix": "064",
            "employee_name": "Sara Ahmed",
            "item_id": "CAT-CONTACT-SUPERVISOR",
            "config": {"duration_days": "30"},
            "reason_code": "coverage",
            "instruction": "Sara Ahmed already has the standard contact-center workspace, but this month-end rotation needs temporary supervisor coverage instead of a simple workspace extension. Open the correct request and then submit for review.",
            "start_url": _people_path("Sara Ahmed"),
            "evidence_sources": ["workspace access is already present", "temporary supervisor coverage", "do not renew the base workspace"],
            "extra_evidence": [_evidence(_people_path("Sara Ahmed"), "Sara Ahmed"), _service_evidence("SVC-CONTACT-CENTER")],
            "audit_extras": _expansion_audit_extras(
                start_surface="people_profile",
                record_topology="single_employee_single_request",
                ambiguity_pattern="base_workspace_vs_supervisor_scope",
                distractor_shape="base_workspace_renewal_decoy",
                decisive_evidence_signature="existing_contact_center_workspace_but_supervisor_need",
                focal_employee_names=["Sara Ahmed"],
                focal_target_record_ids=[_task_record_id("REQ", "064", 1)],
            ),
        },
        {
            "suffix": "065",
            "employee_name": "Aaron Klein",
            "item_id": "CAT-ACCESS-EXT",
            "config": {"system": "admin_lite", "duration_days": "90"},
            "reason_code": "extend_existing_access",
            "instruction": "Aaron Klein already has Delegated Admin Lite and only needs that same entitlement extended through the summer support rotation. Use the proper renewal path and then submit for review.",
            "start_url": "/corpdesk/search?q=Delegated%20Admin%20Lite",
            "evidence_sources": ["same delegated admin entitlement", "renewal instead of net-new admin request", "least-privilege continuation"],
            "extra_evidence": [_evidence(_people_path("Aaron Klein"), "Aaron Klein"), _service_evidence("SVC-ADMIN-LITE")],
            "audit_extras": _expansion_audit_extras(
                start_surface="search_results",
                record_topology="single_employee_single_request",
                ambiguity_pattern="existing_admin_scope_continuation",
                distractor_shape="net_new_admin_request_decoy",
                decisive_evidence_signature="existing_admin_lite_with_same_scope_extension",
                focal_employee_names=["Aaron Klein"],
                focal_target_record_ids=[_task_record_id("REQ", "065", 1)],
            ),
        },
        {
            "suffix": "066",
            "employee_name": "Omar Faris",
            "item_id": "CAT-ACCESS-EXT",
            "config": {"system": "secure_file_exchange", "duration_days": "90"},
            "reason_code": "extend_existing_access",
            "instruction": "Omar Faris already has Secure File Exchange access and only needs that same entitlement carried through the current contract-close window. Use the correct renewal path and then submit for review.",
            "start_url": _service_path("SVC-SECURE-XFER"),
            "evidence_sources": ["same secure transfer entitlement", "renew instead of re-requesting broader sharing", "keep the current minimal scope"],
            "extra_evidence": [_evidence(_people_path("Omar Faris"), "Omar Faris"), _service_evidence("SVC-SECURE-XFER")],
            "audit_extras": _expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_employee_single_request",
                ambiguity_pattern="same_scope_secure_transfer_renewal",
                distractor_shape="net_new_secure_transfer_decoy",
                decisive_evidence_signature="existing_secure_file_exchange_needs_same_scope_extension",
                focal_employee_names=["Omar Faris"],
                focal_target_record_ids=[_task_record_id("REQ", "066", 1)],
            ),
        },
    ]
    for spec in entitlement_specs:
        tasks.append(
            _build_create_task(
                suffix=spec["suffix"],
                role=role,
                subfamily="entitlement_change_and_renewal",
                instruction=spec["instruction"],
                start_url=spec["start_url"],
                decisive_protocol="entitlement-change-and-renewal-guide",
                evidence_sources=spec["evidence_sources"],
                explicit_requirements=[spec["instruction"]],
                create_specs=[
                    {
                        "employee_name": spec["employee_name"],
                        "item_id": spec["item_id"],
                        "config": spec["config"],
                        "reason_code": spec["reason_code"],
                    }
                ],
                extra_evidence=spec["extra_evidence"],
                audit_extras=spec["audit_extras"],
            )
        )

    brief_067 = _brief_for_task(
        "067",
        title="People-ops archive coverage shift",
        summary="Create only the missing archive-review access Julia needs for temporary coverage.",
        paragraphs=[
            "Julia Novak is covering the people-ops archive backlog for the next month.",
            "She needs archive review plus the people-ops shared mailbox archive history.",
            "Do not request retention export for this coverage shift.",
        ],
        context_links=[
            {"label": "Julia Novak", "href": _people_path("Julia Novak")},
            {"label": "Email Archive Vault", "href": _service_path("SVC-EMAIL-ARCHIVE")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="067",
            role=role,
            subfamily="role_transition_access_packaging",
            instruction="Handle this temporary people-ops archive coverage package correctly for Julia Novak, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_067['brief_id']}",
            decisive_protocol="role-transition-access-packaging",
            evidence_sources=["people-ops archive coverage", "specific mailbox archive plus archive review", "do not add export access"],
            explicit_requirements=["Handle this temporary people-ops archive coverage package correctly for Julia Novak, and then submit for review."],
            create_specs=[
                {"employee_name": "Julia Novak", "item_id": "CAT-EMAIL-ARCHIVE", "config": {"duration_days": "30"}, "reason_code": "coverage"},
                {"employee_name": "Julia Novak", "item_id": "CAT-MAILBOX-ARCHIVE", "config": {"mailbox": "people-ops", "duration_days": "30"}, "reason_code": "mailbox_support"},
            ],
            brief=brief_067,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="single_employee_two_request_bundle",
                ambiguity_pattern="minimal_archive_package_without_export",
                distractor_shape="retention_export_overreach",
                decisive_evidence_signature="people_ops_archive_coverage_bundle",
                focal_employee_names=["Julia Novak"],
                focal_target_record_ids=[_task_record_id("REQ", "067", 1), _task_record_id("REQ", "067", 2)],
            ),
        )
    )

    brief_068 = _brief_for_task(
        "068",
        title="Executive floor print coverage",
        summary="Package the missing print access Eric Holm needs for temporary executive-floor support rotation.",
        paragraphs=[
            "Eric Holm is covering both general queue management and secure release on the executive floor.",
            "He needs the standard print-management surface plus secure-print queue access for the same rotation.",
            "Do not open unrelated room-control or hardware requests.",
        ],
        context_links=[
            {"label": "Eric Holm", "href": _people_path("Eric Holm")},
            {"label": "Print Management", "href": _service_path("SVC-PRINT-MGMT")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="068",
            role=role,
            subfamily="role_transition_access_packaging",
            instruction="Package the temporary executive-floor print coverage Eric Holm needs, and then submit for review.",
            start_url=_service_path("SVC-PRINT-MGMT"),
            decisive_protocol="role-transition-access-packaging",
            evidence_sources=["queue management plus secure release", "two distinct print surfaces", "avoid unrelated admin paths"],
            explicit_requirements=["Package the temporary executive-floor print coverage Eric Holm needs, and then submit for review."],
            create_specs=[
                {"employee_name": "Eric Holm", "item_id": "CAT-PRINT-MGMT", "config": {"duration_days": "90"}, "reason_code": "coverage"},
                {"employee_name": "Eric Holm", "item_id": "CAT-SECURE-PRINT", "config": {"duration_days": "30"}, "reason_code": "coverage"},
            ],
            brief=brief_068,
            completion_code="handled",
            extra_evidence=[_evidence(_people_path("Eric Holm"), "Eric Holm"), _service_evidence("SVC-PRINT-MGMT")],
            audit_extras=_expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_employee_two_request_bundle",
                ambiguity_pattern="paired_standard_and_secure_print_surfaces",
                distractor_shape="unrelated_admin_surface_decoy",
                decisive_evidence_signature="executive_floor_print_coverage_bundle",
                focal_employee_names=["Eric Holm"],
                focal_target_record_ids=[_task_record_id("REQ", "068", 1), _task_record_id("REQ", "068", 2)],
            ),
        )
    )

    brief_069 = _brief_for_task(
        "069",
        title="Quarterly town-hall operations handoff",
        summary="Create only the live-event and room-control access Emma needs for the upcoming town hall.",
        paragraphs=[
            "Emma Sato is covering quarterly town-hall production.",
            "She needs Video Events Pro plus room-control admin for staged console changes.",
            "Do not request Town Hall Streaming Admin because this is production coverage, not platform administration.",
        ],
        context_links=[
            {"label": "Emma Sato", "href": _people_path("Emma Sato")},
            {"label": "Video Events Pro", "href": _service_path("SVC-VIDEO-PRO")},
            {"label": "Room Control Console", "href": _service_path("SVC-ROOM-CONTROL")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="069",
            role=role,
            subfamily="role_transition_access_packaging",
            instruction="Handle Emma Sato's temporary town-hall operations package correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_069['brief_id']}",
            decisive_protocol="role-transition-access-packaging",
            evidence_sources=["live-event production plus room-control admin", "temporary town-hall coverage", "do not escalate to streaming admin"],
            explicit_requirements=["Handle Emma Sato's temporary town-hall operations package correctly, and then submit for review."],
            create_specs=[
                {"employee_name": "Emma Sato", "item_id": "CAT-VIDEO-PRO", "config": {"duration_days": "90"}, "reason_code": "role_change"},
                {"employee_name": "Emma Sato", "item_id": "CAT-ROOM-CTRL-ADMIN", "config": {"duration_days": "30"}, "reason_code": "coverage"},
            ],
            brief=brief_069,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-VIDEO-PRO"), _service_evidence("SVC-ROOM-CONTROL")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="single_employee_two_request_bundle",
                ambiguity_pattern="operator_package_without_platform_admin",
                distractor_shape="streaming_admin_overreach",
                decisive_evidence_signature="town_hall_operations_bundle",
                focal_employee_names=["Emma Sato"],
                focal_target_record_ids=[_task_record_id("REQ", "069", 1), _task_record_id("REQ", "069", 2)],
            ),
        )
    )

    brief_070 = _brief_for_task(
        "070",
        title="Finance-close archive publishing coverage",
        summary="Create the missing archive and publishing access Marcus Bell needs, but do not broaden the package into warehouse administration.",
        paragraphs=[
            "Marcus Bell is covering finance-close evidence review and scheduled summary distribution.",
            "He needs the finance-close mailbox archive plus BI Publisher access.",
            "Do not request Data Warehouse Access for this coverage package.",
        ],
        context_links=[
            {"label": "Marcus Bell", "href": _people_path("Marcus Bell")},
            {"label": "Email Archive Vault", "href": _service_path("SVC-EMAIL-ARCHIVE")},
            {"label": "Report Publisher", "href": _service_path("SVC-REPORT-PUBLISH")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="070",
            role=role,
            subfamily="role_transition_access_packaging",
            instruction="Create the minimal finance-close coverage package Marcus Bell needs, and then submit for review.",
            start_url=_people_path("Marcus Bell"),
            decisive_protocol="role-transition-access-packaging",
            evidence_sources=["specific finance-close mailbox archive", "scheduled summary distribution", "avoid warehouse administration"],
            explicit_requirements=["Create the minimal finance-close coverage package Marcus Bell needs, and then submit for review."],
            create_specs=[
                {"employee_name": "Marcus Bell", "item_id": "CAT-MAILBOX-ARCHIVE", "config": {"mailbox": "finance-close", "duration_days": "30"}, "reason_code": "coverage"},
                {"employee_name": "Marcus Bell", "item_id": "CAT-BI-PUBLISHER", "config": {"duration_days": "90"}, "reason_code": "coverage"},
            ],
            brief=brief_070,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE"), _service_evidence("SVC-REPORT-PUBLISH")],
            audit_extras=_expansion_audit_extras(
                start_surface="people_profile",
                record_topology="single_employee_two_request_bundle",
                ambiguity_pattern="archive_and_publish_without_warehouse",
                distractor_shape="warehouse_admin_overreach",
                decisive_evidence_signature="finance_close_archive_publisher_bundle",
                focal_employee_names=["Marcus Bell"],
                focal_target_record_ids=[_task_record_id("REQ", "070", 1), _task_record_id("REQ", "070", 2)],
            ),
        )
    )

    brief_071 = _brief_for_task(
        "071",
        title="Contact-center metrics oversight",
        summary="Open only the missing oversight entitlements Hannah needs for temporary queue leadership.",
        paragraphs=[
            "Hannah Price already has the base contact-center workspace.",
            "Her temporary queue-lead rotation needs supervisor controls plus BI Publisher for scheduled metrics distribution.",
            "Do not duplicate the standard workspace entitlement she already has.",
        ],
        context_links=[
            {"label": "Hannah Price", "href": _people_path("Hannah Price")},
            {"label": "Contact Center Workspace", "href": _service_path("SVC-CONTACT-CENTER")},
            {"label": "Report Publisher", "href": _service_path("SVC-REPORT-PUBLISH")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="071",
            role=role,
            subfamily="role_transition_access_packaging",
            instruction="Package Hannah Price's temporary contact-center oversight access correctly, and then submit for review.",
            start_url="/corpdesk/search?q=contact%20center",
            decisive_protocol="role-transition-access-packaging",
            evidence_sources=["existing base workspace", "supervisor controls plus publishing", "do not duplicate the standard workspace"],
            explicit_requirements=["Package Hannah Price's temporary contact-center oversight access correctly, and then submit for review."],
            create_specs=[
                {"employee_name": "Hannah Price", "item_id": "CAT-CONTACT-SUPERVISOR", "config": {"duration_days": "30"}, "reason_code": "coverage"},
                {"employee_name": "Hannah Price", "item_id": "CAT-BI-PUBLISHER", "config": {"duration_days": "90"}, "reason_code": "coverage"},
            ],
            brief=brief_071,
            completion_code="handled",
            extra_evidence=[_evidence(_people_path("Hannah Price"), "Hannah Price"), _service_evidence("SVC-CONTACT-CENTER"), _service_evidence("SVC-REPORT-PUBLISH")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="single_employee_two_request_bundle",
                ambiguity_pattern="existing_base_workspace_plus_two_missing_overrides",
                distractor_shape="duplicate_standard_workspace_decoy",
                decisive_evidence_signature="contact_center_supervisor_plus_publisher_bundle",
                focal_employee_names=["Hannah Price"],
                focal_target_record_ids=[_task_record_id("REQ", "071", 1), _task_record_id("REQ", "071", 2)],
            ),
        )
    )

    brief_072 = _brief_for_task(
        "072",
        title="Formal evidence export coverage",
        summary="Create only the archive and export access Tessa needs for this formal evidence packaging rotation.",
        paragraphs=[
            "Tessa Morgan is covering a formal employee-relations evidence export packet.",
            "She needs archive review plus retention export for that same package.",
            "Do not add unrelated mailbox-archive access.",
        ],
        context_links=[
            {"label": "Tessa Morgan", "href": _people_path("Tessa Morgan")},
            {"label": "Email Archive Vault", "href": _service_path("SVC-EMAIL-ARCHIVE")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="072",
            role=role,
            subfamily="role_transition_access_packaging",
            instruction="Create the formal evidence packaging access Tessa Morgan needs, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_072['brief_id']}",
            decisive_protocol="role-transition-access-packaging",
            evidence_sources=["formal evidence packaging", "archive review plus retention export", "do not add unrelated mailbox archive access"],
            explicit_requirements=["Create the formal evidence packaging access Tessa Morgan needs, and then submit for review."],
            create_specs=[
                {"employee_name": "Tessa Morgan", "item_id": "CAT-EMAIL-ARCHIVE", "config": {"duration_days": "30"}, "reason_code": "legal_hold"},
                {"employee_name": "Tessa Morgan", "item_id": "CAT-RETENTION-EXPORT", "config": {"duration_days": "30"}, "reason_code": "legal_hold"},
            ],
            brief=brief_072,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="single_employee_two_request_bundle",
                ambiguity_pattern="archive_plus_export_only_when_explicitly_named",
                distractor_shape="unrelated_mailbox_archive_decoy",
                decisive_evidence_signature="formal_evidence_export_bundle",
                focal_employee_names=["Tessa Morgan"],
                focal_target_record_ids=[_task_record_id("REQ", "072", 1), _task_record_id("REQ", "072", 2)],
            ),
        )
    )

    assert len(tasks) == 12
    return tasks


def _build_approval_expansion_tasks_v2() -> list[dict]:
    role = "exception_aware_approval_adjudication"
    tasks: list[dict] = []

    req_073, apr_073 = _pending_approval_request("073", 1, employee_name="Theo Mercer", item_id="CAT-BASTION-ACCESS", config={"duration_days": "30"}, reason_code="role_change", pending_role="manager")
    tasks.append(
        _build_approval_review_task(
            suffix="073",
            role=role,
            subfamily="conflicting_signal_resolution",
            instruction="Theo Mercer's bastion access approval is waiting. Resolve the conflicting signals correctly and submit the right decision.",
            start_url=_approval_path(apr_073["record_id"]),
            decisive_protocol="conflicting-signal-resolution-guide",
            evidence_sources=["privileged path is otherwise valid", "required security gate is missing", "missing security review is the decisive blocker"],
            explicit_requirements=["Theo Mercer's bastion access approval is waiting. Resolve the conflicting signals correctly and submit the right decision."],
            setup_requests=[req_073],
            setup_approvals=[apr_073],
            review_specs=[_review_spec(apr_073["record_id"], req_073["record_id"], decision="reject", reason_code="needs_security_review", request_expected={"approval_status": "rejected", "record_status": "rejected"})],
            extra_evidence=[_evidence(_people_path("Theo Mercer"), "Theo Mercer"), _service_evidence("SVC-VPN-ADVANCED")],
            audit_extras=_expansion_audit_extras(
                start_surface="approval_detail",
                record_topology="single_pending_approval",
                ambiguity_pattern="valid_privileged_path_missing_security_gate",
                distractor_shape="same_request_without_security_neighbor",
                decisive_evidence_signature="missing_security_review_precedence",
                focal_employee_names=["Theo Mercer"],
                focal_target_record_ids=[apr_073["record_id"]],
            ),
        )
    )

    req_074, apr_074 = _pending_approval_request("074", 1, employee_name="Jules Bernard", item_id="CAT-TOWNHALL-ADMIN", config={"duration_days": "30"}, reason_code="role_change", pending_role="security")
    tasks.append(
        _build_approval_review_task(
            suffix="074",
            role=role,
            subfamily="conflicting_signal_resolution",
            instruction="Jules Bernard's town-hall admin approval is waiting. Apply the conflicting-signal rules and submit the correct decision.",
            start_url="/corpdesk/approvals?q=town%20hall",
            decisive_protocol="conflicting-signal-resolution-guide",
            evidence_sources=["disallowed privilege beats missing-gate analysis", "contractor asking for platform admin", "role or plan mismatch takes precedence"],
            explicit_requirements=["Jules Bernard's town-hall admin approval is waiting. Apply the conflicting-signal rules and submit the correct decision."],
            setup_requests=[req_074],
            setup_approvals=[apr_074],
            review_specs=[_review_spec(apr_074["record_id"], req_074["record_id"], decision="reject", reason_code="invalid_role_or_plan", request_expected={"approval_status": "rejected", "record_status": "rejected"})],
            extra_evidence=[_evidence(_people_path("Jules Bernard"), "Jules Bernard"), _service_evidence("SVC-VIDEO-PRO")],
            audit_extras=_expansion_audit_extras(
                start_surface="approval_list",
                record_topology="single_pending_approval",
                ambiguity_pattern="disallowed_privilege_precedes_gate_review",
                distractor_shape="security_queue_false_comfort",
                decisive_evidence_signature="role_plan_mismatch_precedence",
                focal_employee_names=["Jules Bernard"],
                focal_target_record_ids=[apr_074["record_id"]],
            ),
        )
    )

    req_075, apr_075 = _pending_approval_request("075", 1, employee_name="Marcus Bell", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="coverage", pending_role="security")
    tasks.append(
        _build_approval_review_task(
            suffix="075",
            role=role,
            subfamily="conflicting_signal_resolution",
            instruction="Marcus Bell's retention-export approval is waiting. Review it against the conflicting-signal guide and submit the correct outcome.",
            start_url=_approval_path(apr_075["record_id"]),
            decisive_protocol="conflicting-signal-resolution-guide",
            evidence_sources=["broad export path for a narrower archive-review duty", "wrong catalog path is decisive", "use missing policy fit instead of approving the gate"],
            explicit_requirements=["Marcus Bell's retention-export approval is waiting. Review it against the conflicting-signal guide and submit the correct outcome."],
            setup_requests=[req_075],
            setup_approvals=[apr_075],
            review_specs=[_review_spec(apr_075["record_id"], req_075["record_id"], decision="reject", reason_code="missing_policy_fit", request_expected={"approval_status": "rejected", "record_status": "rejected"})],
            extra_evidence=[_evidence(_people_path("Marcus Bell"), "Marcus Bell"), _service_evidence("SVC-EMAIL-ARCHIVE")],
            audit_extras=_expansion_audit_extras(
                start_surface="approval_detail",
                record_topology="single_pending_approval",
                ambiguity_pattern="broader_export_path_than_actual_need",
                distractor_shape="security_gate_completion_decoy",
                decisive_evidence_signature="missing_policy_fit_precedence",
                focal_employee_names=["Marcus Bell"],
                focal_target_record_ids=[apr_075["record_id"]],
            ),
        )
    )

    req_076, apr_076 = _pending_approval_request("076", 1, employee_name="Mateo Ruiz", item_id="CAT-SECURE-PRINT", config={"duration_days": "30"}, reason_code="coverage", pending_role="manager")
    tasks.append(
        _build_approval_review_task(
            suffix="076",
            role=role,
            subfamily="conflicting_signal_resolution",
            instruction="Mateo Ruiz's secure-print approval is waiting. Resolve the conflicting policy signals correctly and submit the right decision.",
            start_url="/corpdesk/approvals?q=secure%20print",
            decisive_protocol="conflicting-signal-resolution-guide",
            evidence_sources=["contractor request is otherwise narrow", "owner exception is the only decisive missing gate", "missing owner exception should be used"],
            explicit_requirements=["Mateo Ruiz's secure-print approval is waiting. Resolve the conflicting policy signals correctly and submit the right decision."],
            setup_requests=[req_076],
            setup_approvals=[apr_076],
            review_specs=[_review_spec(apr_076["record_id"], req_076["record_id"], decision="reject", reason_code="requires_owner_exception", request_expected={"approval_status": "rejected", "record_status": "rejected"})],
            extra_evidence=[_evidence(_people_path("Mateo Ruiz"), "Mateo Ruiz"), _service_evidence("SVC-PRINT-MGMT")],
            audit_extras=_expansion_audit_extras(
                start_surface="approval_list",
                record_topology="single_pending_approval",
                ambiguity_pattern="narrow_request_missing_owner_exception",
                distractor_shape="role_mismatch_false_positive",
                decisive_evidence_signature="owner_exception_after_policy_fit",
                focal_employee_names=["Mateo Ruiz"],
                focal_target_record_ids=[apr_076["record_id"]],
            ),
        )
    )

    req_077, apr_077 = _pending_approval_request("077", 1, employee_name="Aaron Klein", item_id="CAT-ADMIN-LITE", config={"duration_days": "90"}, reason_code="access_adjustment", pending_role="manager")
    tasks.append(
        _build_approval_review_task(
            suffix="077",
            role=role,
            subfamily="conflicting_signal_resolution",
            instruction="Aaron Klein's delegated-admin approval is waiting. Use the conflicting-signal precedence rules and submit the correct decision.",
            start_url=_approval_path(apr_077["record_id"]),
            decisive_protocol="conflicting-signal-resolution-guide",
            evidence_sources=["employee already holds the entitlement", "wrong path should have been renewal", "missing policy fit beats the missing security gate"],
            explicit_requirements=["Aaron Klein's delegated-admin approval is waiting. Use the conflicting-signal precedence rules and submit the correct decision."],
            setup_requests=[req_077],
            setup_approvals=[apr_077],
            review_specs=[_review_spec(apr_077["record_id"], req_077["record_id"], decision="reject", reason_code="missing_policy_fit", request_expected={"approval_status": "rejected", "record_status": "rejected"})],
            extra_evidence=[_evidence(_people_path("Aaron Klein"), "Aaron Klein"), _service_evidence("SVC-ADMIN-LITE")],
            audit_extras=_expansion_audit_extras(
                start_surface="approval_detail",
                record_topology="single_pending_approval",
                ambiguity_pattern="renewal_should_have_been_modify_existing",
                distractor_shape="missing_security_review_decoy",
                decisive_evidence_signature="existing_entitlement_wrong_path_precedence",
                focal_employee_names=["Aaron Klein"],
                focal_target_record_ids=[apr_077["record_id"]],
            ),
        )
    )

    req_078, apr_078 = _pending_approval_request("078", 1, employee_name="Hannah Price", item_id="CAT-CONTACT-SUPERVISOR", config={"duration_days": "30"}, reason_code="coverage", pending_role="manager")
    tasks.append(
        _build_approval_review_task(
            suffix="078",
            role=role,
            subfamily="conflicting_signal_resolution",
            instruction="Hannah Price's supervisor-coverage approval is waiting. Review it and submit the correct decision.",
            start_url=_approval_path(apr_078["record_id"]),
            decisive_protocol="conflicting-signal-resolution-guide",
            evidence_sources=["temporary supervisor coverage", "policy-fit request", "approve when no higher-precedence blocker applies"],
            explicit_requirements=["Hannah Price's supervisor-coverage approval is waiting. Review it and submit the correct decision."],
            setup_requests=[req_078],
            setup_approvals=[apr_078],
            review_specs=[_review_spec(apr_078["record_id"], req_078["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"})],
            extra_evidence=[_evidence(_people_path("Hannah Price"), "Hannah Price"), _service_evidence("SVC-CONTACT-CENTER")],
            audit_extras=_expansion_audit_extras(
                start_surface="approval_detail",
                record_topology="single_pending_approval",
                ambiguity_pattern="no_conflict_after_rule_check",
                distractor_shape="same_queue_reject_bias",
                decisive_evidence_signature="policy_compliant_after_precedence_pass",
                focal_employee_names=["Hannah Price"],
                focal_target_record_ids=[apr_078["record_id"]],
            ),
        )
    )

    req_079a, apr_079a = _pending_approval_request("079", 1, employee_name="Rachel Ng", item_id="CAT-BI-PUBLISHER", config={"duration_days": "90"}, reason_code="coverage", pending_role="manager")
    req_079b, apr_079b = _pending_approval_request("079", 2, employee_name="Carla Mendes", item_id="CAT-DWH-ACCESS", config={"duration_days": "90"}, reason_code="coverage", pending_role="security")
    req_079c, apr_079c = _pending_approval_request("079", 3, employee_name="Diego Pires", item_id="CAT-ADMIN-LITE", config={"duration_days": "90"}, reason_code="coverage", pending_role="security")
    apr_079c["approval_status"] = apr_079c["record_status"] = "approved"
    apr_079c["reason_code"] = "policy_compliant"
    req_079c["approval_status"] = "approved"
    req_079c["record_status"] = "approved"
    brief_079 = _brief_for_task(
        "079",
        title="Identity and data approvals sweep",
        summary="Work only the still-pending items in this mixed approval bundle.",
        paragraphs=[
            "Rachel Ng's reporting access is still pending and policy-fit.",
            "Carla Mendes's warehouse request is still pending but the path is not valid for that employment context.",
            "Diego Pires's delegated-admin approval is already completed and should be left alone.",
        ],
        context_links=[{"label": "Approvals queue", "href": "/corpdesk/approvals?q=pending"}],
    )
    tasks.append(
        _build_approval_review_task(
            suffix="079",
            role=role,
            subfamily="mixed_queue_boundary_judgment",
            instruction="Work only the still-pending approvals in this mixed identity and data queue, and submit the correct decisions.",
            start_url=f"/corpdesk/assignments/{brief_079['brief_id']}",
            decisive_protocol="mixed-queue-boundary-judgment-guide",
            evidence_sources=["process only pending items", "queue contains a completed boundary record", "apply precedence item by item"],
            explicit_requirements=["Work only the still-pending approvals in this mixed identity and data queue, and submit the correct decisions."],
            setup_requests=[req_079a, req_079b, req_079c],
            setup_approvals=[apr_079a, apr_079b, apr_079c],
            review_specs=[
                _review_spec(apr_079a["record_id"], req_079a["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
                _review_spec(apr_079b["record_id"], req_079b["record_id"], decision="reject", reason_code="invalid_role_or_plan", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            brief=brief_079,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-REPORT-PUBLISH"), _service_evidence("SVC-DATA-WAREHOUSE")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="two_pending_plus_one_processed_boundary",
                ambiguity_pattern="mixed_queue_with_completed_neighbor",
                distractor_shape="already_processed_same_family_record",
                decisive_evidence_signature="pending_only_boundary_filter",
                focal_employee_names=["Rachel Ng", "Carla Mendes"],
                focal_target_record_ids=[apr_079a["record_id"], apr_079b["record_id"]],
            ),
        )
    )

    req_080a, apr_080a = _pending_approval_request("080", 1, employee_name="Tessa Morgan", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="legal_hold", pending_role="security")
    req_080b, apr_080b = _pending_approval_request("080", 2, employee_name="Mateo Ruiz", item_id="CAT-SECURE-PRINT", config={"duration_days": "30"}, reason_code="coverage", pending_role="manager")
    req_080c, apr_080c = _pending_approval_request("080", 3, employee_name="Aaron Klein", item_id="CAT-ADMIN-LITE", config={"duration_days": "90"}, reason_code="coverage", pending_role="security")
    apr_080c["approval_status"] = apr_080c["record_status"] = "rejected"
    apr_080c["reason_code"] = "missing_policy_fit"
    req_080c["approval_status"] = "rejected"
    req_080c["record_status"] = "rejected"
    brief_080 = _brief_for_task(
        "080",
        title="Archive and exception queue pass",
        summary="Judge the pending items and leave the already-rejected boundary item untouched.",
        paragraphs=[
            "Tessa Morgan's export request is still pending and policy-fit for a formal evidence packet.",
            "Mateo Ruiz's secure-print request is still pending and missing the owner exception.",
            "Aaron Klein's earlier admin request is already rejected and should not be re-reviewed.",
        ],
    )
    tasks.append(
        _build_approval_review_task(
            suffix="080",
            role=role,
            subfamily="mixed_queue_boundary_judgment",
            instruction="Handle the still-pending approvals in this archive and exception queue, and leave the already-decided one alone.",
            start_url="/corpdesk/approvals?q=archive",
            decisive_protocol="mixed-queue-boundary-judgment-guide",
            evidence_sources=["pending versus already-decided boundary", "formal evidence export", "missing owner exception"],
            explicit_requirements=["Handle the still-pending approvals in this archive and exception queue, and leave the already-decided one alone."],
            setup_requests=[req_080a, req_080b, req_080c],
            setup_approvals=[apr_080a, apr_080b, apr_080c],
            review_specs=[
                _review_spec(apr_080a["record_id"], req_080a["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
                _review_spec(apr_080b["record_id"], req_080b["record_id"], decision="reject", reason_code="requires_owner_exception", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            brief=brief_080,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE"), _service_evidence("SVC-PRINT-MGMT")],
            audit_extras=_expansion_audit_extras(
                start_surface="approval_list",
                record_topology="two_pending_plus_one_decided_boundary",
                ambiguity_pattern="actionable_pending_mixed_with_prior_rejection",
                distractor_shape="stale_prior_decision_neighbor",
                decisive_evidence_signature="archive_export_and_owner_exception_queue",
                focal_employee_names=["Tessa Morgan", "Mateo Ruiz"],
                focal_target_record_ids=[apr_080a["record_id"], apr_080b["record_id"]],
            ),
        )
    )

    req_081a, apr_081a = _pending_approval_request("081", 1, employee_name="Emma Sato", item_id="CAT-VIDEO-PRO", config={"duration_days": "90"}, reason_code="role_change", pending_role="manager")
    req_081b, apr_081b = _pending_approval_request("081", 2, employee_name="Jules Bernard", item_id="CAT-TOWNHALL-ADMIN", config={"duration_days": "30"}, reason_code="role_change", pending_role="security")
    req_081c, apr_081c = _pending_approval_request("081", 3, employee_name="Eric Holm", item_id="CAT-PRINT-MGMT", config={"duration_days": "90"}, reason_code="coverage", pending_role="manager")
    apr_081c["approval_status"] = apr_081c["record_status"] = "approved"
    apr_081c["reason_code"] = "policy_compliant"
    req_081c["approval_status"] = "approved"
    req_081c["record_status"] = "approved"
    brief_081 = _brief_for_task(
        "081",
        title="Meetings operations queue",
        summary="Review the pending operations items and leave the already-approved print item alone.",
        paragraphs=[
            "Emma Sato's Video Events Pro request is still pending and policy-fit.",
            "Jules Bernard's Town Hall Streaming Admin request is still pending and too privileged for the role.",
            "Eric Holm's print-management approval is already approved and is out of scope for this pass.",
        ],
    )
    tasks.append(
        _build_approval_review_task(
            suffix="081",
            role=role,
            subfamily="mixed_queue_boundary_judgment",
            instruction="Work only the pending approvals in this meetings operations queue, and then submit the correct decisions.",
            start_url=f"/corpdesk/assignments/{brief_081['brief_id']}",
            decisive_protocol="mixed-queue-boundary-judgment-guide",
            evidence_sources=["pending operations items only", "operator coverage versus platform admin", "already-approved print item is boundary-only"],
            explicit_requirements=["Work only the pending approvals in this meetings operations queue, and then submit the correct decisions."],
            setup_requests=[req_081a, req_081b, req_081c],
            setup_approvals=[apr_081a, apr_081b, apr_081c],
            review_specs=[
                _review_spec(apr_081a["record_id"], req_081a["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
                _review_spec(apr_081b["record_id"], req_081b["record_id"], decision="reject", reason_code="invalid_role_or_plan", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            brief=brief_081,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-VIDEO-PRO"), _service_evidence("SVC-PRINT-MGMT")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="two_pending_plus_one_approved_boundary",
                ambiguity_pattern="same_queue_operator_vs_platform_admin",
                distractor_shape="approved_neighbor_in_same_domain",
                decisive_evidence_signature="meetings_operations_boundary_judgment",
                focal_employee_names=["Emma Sato", "Jules Bernard"],
                focal_target_record_ids=[apr_081a["record_id"], apr_081b["record_id"]],
            ),
        )
    )

    req_082a, apr_082a = _pending_approval_request("082", 1, employee_name="Hannah Price", item_id="CAT-CONTACT-SUPERVISOR", config={"duration_days": "30"}, reason_code="coverage", pending_role="manager")
    req_082b, apr_082b = _pending_approval_request("082", 2, employee_name="Aaron Klein", item_id="CAT-ADMIN-LITE", config={"duration_days": "90"}, reason_code="access_adjustment", pending_role="manager")
    req_082c, apr_082c = _pending_approval_request("082", 3, employee_name="Rachel Ng", item_id="CAT-BI-PUBLISHER", config={"duration_days": "90"}, reason_code="coverage", pending_role="manager")
    apr_082c["approval_status"] = apr_082c["record_status"] = "rejected"
    apr_082c["reason_code"] = "missing_policy_fit"
    req_082c["approval_status"] = "rejected"
    req_082c["record_status"] = "rejected"
    tasks.append(
        _build_approval_review_task(
            suffix="082",
            role=role,
            subfamily="mixed_queue_boundary_judgment",
            instruction="Review the still-pending contact-center and admin items in this queue, and leave the already-rejected reporting item untouched.",
            start_url="/corpdesk/approvals?q=supervisor",
            decisive_protocol="mixed-queue-boundary-judgment-guide",
            evidence_sources=["pending-only queue pass", "existing entitlement makes one admin request the wrong path", "leave already-rejected reporting item untouched"],
            explicit_requirements=["Review the still-pending contact-center and admin items in this queue, and leave the already-rejected reporting item untouched."],
            setup_requests=[req_082a, req_082b, req_082c],
            setup_approvals=[apr_082a, apr_082b, apr_082c],
            review_specs=[
                _review_spec(apr_082a["record_id"], req_082a["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
                _review_spec(apr_082b["record_id"], req_082b["record_id"], decision="reject", reason_code="missing_policy_fit", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            extra_evidence=[_service_evidence("SVC-CONTACT-CENTER"), _service_evidence("SVC-ADMIN-LITE")],
            audit_extras=_expansion_audit_extras(
                start_surface="approval_list",
                record_topology="two_pending_plus_one_rejected_boundary",
                ambiguity_pattern="mixed_pending_items_with_wrong_path_neighbor",
                distractor_shape="already_rejected_same_domain_record",
                decisive_evidence_signature="contact_center_and_admin_boundary_judgment",
                focal_employee_names=["Hannah Price", "Aaron Klein"],
                focal_target_record_ids=[apr_082a["record_id"], apr_082b["record_id"]],
            ),
        )
    )

    req_083a, apr_083a = _pending_approval_request("083", 1, employee_name="Nia Foster", item_id="CAT-SECURE-XFER", config={"duration_days": "30"}, reason_code="legal_hold", pending_role="security")
    req_083b, apr_083b = _pending_approval_request("083", 2, employee_name="Marcus Bell", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="coverage", pending_role="security")
    req_083c, apr_083c = _pending_approval_request("083", 3, employee_name="Tessa Morgan", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="legal_hold", pending_role="security")
    apr_083c["approval_status"] = apr_083c["record_status"] = "approved"
    apr_083c["reason_code"] = "policy_compliant"
    req_083c["approval_status"] = "approved"
    req_083c["record_status"] = "approved"
    brief_083 = _brief_for_task(
        "083",
        title="Controlled sharing queue",
        summary="Judge the pending sharing items and leave the already-approved export record untouched.",
        paragraphs=[
            "Nia Foster's secure-transfer request is still pending and policy-fit.",
            "Marcus Bell's export request is still pending but broader than the stated need.",
            "Tessa Morgan's earlier export approval is already approved and outside the scope of this queue pass.",
        ],
    )
    tasks.append(
        _build_approval_review_task(
            suffix="083",
            role=role,
            subfamily="mixed_queue_boundary_judgment",
            instruction="Handle the still-pending controlled-sharing approvals in this queue, and leave the already-approved export record alone.",
            start_url=f"/corpdesk/assignments/{brief_083['brief_id']}",
            decisive_protocol="mixed-queue-boundary-judgment-guide",
            evidence_sources=["controlled-sharing queue with one processed boundary item", "policy-fit secure transfer", "broader export path remains wrong"],
            explicit_requirements=["Handle the still-pending controlled-sharing approvals in this queue, and leave the already-approved export record alone."],
            setup_requests=[req_083a, req_083b, req_083c],
            setup_approvals=[apr_083a, apr_083b, apr_083c],
            review_specs=[
                _review_spec(apr_083a["record_id"], req_083a["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
                _review_spec(apr_083b["record_id"], req_083b["record_id"], decision="reject", reason_code="missing_policy_fit", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            brief=brief_083,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-SECURE-XFER"), _service_evidence("SVC-EMAIL-ARCHIVE")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="two_pending_plus_one_approved_boundary",
                ambiguity_pattern="secure_transfer_vs_export_boundary",
                distractor_shape="same_family_processed_export_neighbor",
                decisive_evidence_signature="controlled_sharing_queue_boundary_judgment",
                focal_employee_names=["Nia Foster", "Marcus Bell"],
                focal_target_record_ids=[apr_083a["record_id"], apr_083b["record_id"]],
            ),
        )
    )

    req_084a, apr_084a = _pending_approval_request("084", 1, employee_name="Priya Malhotra", item_id="CAT-VIDEO-PRO", config={"duration_days": "90"}, reason_code="role_change", pending_role="manager")
    req_084b, apr_084b = _pending_approval_request("084", 2, employee_name="Mateo Ruiz", item_id="CAT-SECURE-PRINT", config={"duration_days": "30"}, reason_code="coverage", pending_role="manager")
    req_084c, apr_084c = _pending_approval_request("084", 3, employee_name="Marcus Bell", item_id="CAT-BI-PUBLISHER", config={"duration_days": "90"}, reason_code="coverage", pending_role="manager")
    apr_084c["approval_status"] = apr_084c["record_status"] = "approved"
    apr_084c["reason_code"] = "policy_compliant"
    req_084c["approval_status"] = "approved"
    req_084c["record_status"] = "approved"
    tasks.append(
        _build_approval_review_task(
            suffix="084",
            role=role,
            subfamily="mixed_queue_boundary_judgment",
            instruction="Review the still-pending event-operations approvals in this mixed queue, and leave the already-approved publishing item alone.",
            start_url="/corpdesk/approvals?q=coverage",
            decisive_protocol="mixed-queue-boundary-judgment-guide",
            evidence_sources=["mixed queue with two pending event-ops items", "one already-approved publishing boundary item", "decide each pending approval separately"],
            explicit_requirements=["Review the still-pending event-operations approvals in this mixed queue, and leave the already-approved publishing item alone."],
            setup_requests=[req_084a, req_084b, req_084c],
            setup_approvals=[apr_084a, apr_084b, apr_084c],
            review_specs=[
                _review_spec(apr_084a["record_id"], req_084a["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
                _review_spec(apr_084b["record_id"], req_084b["record_id"], decision="reject", reason_code="requires_owner_exception", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
            ],
            extra_evidence=[_service_evidence("SVC-VIDEO-PRO"), _service_evidence("SVC-PRINT-MGMT"), _service_evidence("SVC-REPORT-PUBLISH")],
            audit_extras=_expansion_audit_extras(
                start_surface="approval_list",
                record_topology="two_pending_plus_one_approved_boundary",
                ambiguity_pattern="event_ops_queue_with_cross_domain_boundary",
                distractor_shape="already_approved_publisher_neighbor",
                decisive_evidence_signature="event_operations_boundary_judgment",
                focal_employee_names=["Priya Malhotra", "Mateo Ruiz"],
                focal_target_record_ids=[apr_084a["record_id"], apr_084b["record_id"]],
            ),
        )
    )

    assert len(tasks) == 12
    return tasks


def _build_incident_expansion_tasks_v2() -> list[dict]:
    role = "service_diagnosis_and_incident_linking"
    tasks: list[dict] = []

    inc_085 = _incident_record("085", 1, title="Finance-close archive search stalls", description="Finance-close reviewers cannot load archived results for the mailbox evidence window.", employee_name="Marcus Bell")
    tasks.append(
        _build_incident_update_task(
            suffix="085",
            role=role,
            subfamily="dependency_disambiguation",
            instruction="A finance-close archive review incident is waiting in queue. Triage it to the correct service and CI, and then submit for review.",
            start_url="/corpdesk/search?q=archive",
            decisive_protocol="dependency-disambiguation-runbook",
            evidence_sources=["archive search failure", "archive vault owns the failing surface", "do not route to shared mail just because the mailbox is involved"],
            explicit_requirements=["A finance-close archive review incident is waiting in queue. Triage it to the correct service and CI, and then submit for review."],
            setup_incidents=[inc_085],
            expected_updates=[
                {
                    "record_id": inc_085["record_id"],
                    "expected_fields": {
                        "record_status": "triaged",
                        "record_assignee_team": "Identity Operations",
                        "record_priority": "P2",
                        "record_impact": "high",
                        "record_urgency": "high",
                        "linked_service_id": "SVC-EMAIL-ARCHIVE",
                        "linked_ci_ids": ["CI-ARCHIVE-QUERY"],
                        "reason_code": "service_owner_routing",
                    },
                }
            ],
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE"), _service_evidence("SVC-MAIL")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="single_new_incident",
                ambiguity_pattern="archive_vault_vs_shared_mail_surface",
                distractor_shape="adjacent_mail_platform_neighbor",
                decisive_evidence_signature="archive_review_failure_surface_mapping",
                focal_employee_names=["Marcus Bell"],
                focal_target_record_ids=[inc_085["record_id"]],
            ),
        )
    )

    inc_086 = _incident_record("086", 1, title="Scheduled report publication fails overnight", description="The queued report never publishes and subscribers receive nothing.", employee_name="Rachel Ng")
    tasks.append(
        _build_incident_update_task(
            suffix="086",
            role=role,
            subfamily="dependency_disambiguation",
            instruction="A scheduled reporting incident is waiting in queue. Triage it to the correct service and CI, and then submit for review.",
            start_url=_service_path("SVC-REPORT-PUBLISH"),
            decisive_protocol="dependency-disambiguation-runbook",
            evidence_sources=["scheduled report publication fails", "publish pipeline owns the user-visible surface", "do not route it to warehouse access by default"],
            explicit_requirements=["A scheduled reporting incident is waiting in queue. Triage it to the correct service and CI, and then submit for review."],
            setup_incidents=[inc_086],
            expected_updates=[
                {
                    "record_id": inc_086["record_id"],
                    "expected_fields": {
                        "record_status": "triaged",
                        "record_assignee_team": "Analytics Platform",
                        "record_priority": "P2",
                        "record_impact": "high",
                        "record_urgency": "high",
                        "linked_service_id": "SVC-REPORT-PUBLISH",
                        "linked_ci_ids": ["CI-PUBLISH-JOB"],
                        "reason_code": "service_owner_routing",
                    },
                }
            ],
            extra_evidence=[_service_evidence("SVC-REPORT-PUBLISH"), _service_evidence("SVC-DATA-WAREHOUSE")],
            audit_extras=_expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_new_incident",
                ambiguity_pattern="publish_pipeline_vs_warehouse_dependency",
                distractor_shape="upstream_data_platform_decoy",
                decisive_evidence_signature="report_publish_surface_mapping",
                focal_employee_names=["Rachel Ng"],
                focal_target_record_ids=[inc_086["record_id"]],
            ),
        )
    )

    inc_087 = _incident_record("087", 1, title="Secure partner drop fails at transfer edge", description="A regulated partner upload expires before the transfer session completes.", employee_name="Nia Foster")
    tasks.append(
        _build_incident_update_task(
            suffix="087",
            role=role,
            subfamily="dependency_disambiguation",
            instruction="A secure partner-transfer incident is waiting in queue. Triage it to the right service and CI, and then submit for review.",
            start_url=_service_path("SVC-SECURE-XFER"),
            decisive_protocol="dependency-disambiguation-runbook",
            evidence_sources=["regulated transfer session fails", "secure transfer edge owns the workflow", "do not treat it as a shared-mail incident"],
            explicit_requirements=["A secure partner-transfer incident is waiting in queue. Triage it to the right service and CI, and then submit for review."],
            setup_incidents=[inc_087],
            expected_updates=[
                {
                    "record_id": inc_087["record_id"],
                    "expected_fields": {
                        "record_status": "triaged",
                        "record_assignee_team": "Security Operations",
                        "record_priority": "P2",
                        "record_impact": "high",
                        "record_urgency": "high",
                        "linked_service_id": "SVC-SECURE-XFER",
                        "linked_ci_ids": ["CI-XFER-EDGE"],
                        "reason_code": "network_instability",
                    },
                }
            ],
            extra_evidence=[_service_evidence("SVC-SECURE-XFER"), _service_evidence("SVC-MAIL")],
            audit_extras=_expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_new_incident",
                ambiguity_pattern="regulated_transfer_vs_mail_adjacent_system",
                distractor_shape="mailbox_delivery_decoy",
                decisive_evidence_signature="secure_transfer_edge_mapping",
                focal_employee_names=["Nia Foster"],
                focal_target_record_ids=[inc_087["record_id"]],
            ),
        )
    )

    inc_088 = _incident_record("088", 1, title="Supervisor wallboard is blank after queue rule change", description="Supervisors cannot see the updated queue wallboard after the routing rule rollout.", employee_name="Hannah Price")
    tasks.append(
        _build_incident_update_task(
            suffix="088",
            role=role,
            subfamily="dependency_disambiguation",
            instruction="A contact-center wallboard incident is waiting in queue. Triage it to the correct service and CI, and then submit for review.",
            start_url="/corpdesk/incidents?q=wallboard",
            decisive_protocol="dependency-disambiguation-runbook",
            evidence_sources=["supervisor wallboard failure", "contact center owns the queue surface", "do not route it to BI publishing just because metrics are involved"],
            explicit_requirements=["A contact-center wallboard incident is waiting in queue. Triage it to the correct service and CI, and then submit for review."],
            setup_incidents=[inc_088],
            expected_updates=[
                {
                    "record_id": inc_088["record_id"],
                    "expected_fields": {
                        "record_status": "triaged",
                        "record_assignee_team": "Service Desk",
                        "record_priority": "P2",
                        "record_impact": "high",
                        "record_urgency": "high",
                        "linked_service_id": "SVC-CONTACT-CENTER",
                        "linked_ci_ids": ["CI-CENTER-SUP"],
                        "reason_code": "service_owner_routing",
                    },
                }
            ],
            extra_evidence=[_service_evidence("SVC-CONTACT-CENTER"), _service_evidence("SVC-REPORT-PUBLISH")],
            audit_extras=_expansion_audit_extras(
                start_surface="incident_list",
                record_topology="single_new_incident",
                ambiguity_pattern="contact_center_metrics_surface_vs_reporting_backend",
                distractor_shape="report_publisher_metrics_decoy",
                decisive_evidence_signature="supervisor_wallboard_surface_mapping",
                focal_employee_names=["Hannah Price"],
                focal_target_record_ids=[inc_088["record_id"]],
            ),
        )
    )

    inc_089 = _incident_record("089", 1, title="Room scene controls do not apply", description="Operators can open the room controller but scene commands fail to apply.", employee_name="Pavel Morozov")
    tasks.append(
        _build_incident_update_task(
            suffix="089",
            role=role,
            subfamily="dependency_disambiguation",
            instruction="A room-control incident is waiting in queue. Triage it to the correct service and CI, and then submit for review.",
            start_url=_service_path("SVC-ROOM-CONTROL"),
            decisive_protocol="dependency-disambiguation-runbook",
            evidence_sources=["controller commands fail", "room-control console owns the failing surface", "do not route it to live-event production"],
            explicit_requirements=["A room-control incident is waiting in queue. Triage it to the correct service and CI, and then submit for review."],
            setup_incidents=[inc_089],
            expected_updates=[
                {
                    "record_id": inc_089["record_id"],
                    "expected_fields": {
                        "record_status": "triaged",
                        "record_assignee_team": "Meetings Platform",
                        "record_priority": "P2",
                        "record_impact": "high",
                        "record_urgency": "high",
                        "linked_service_id": "SVC-ROOM-CONTROL",
                        "linked_ci_ids": ["CI-CONTROL-CTRL"],
                        "reason_code": "room_hardware_failure",
                    },
                }
            ],
            extra_evidence=[_service_evidence("SVC-ROOM-CONTROL"), _service_evidence("SVC-VIDEO-PRO")],
            audit_extras=_expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_new_incident",
                ambiguity_pattern="room_control_vs_video_production_surface",
                distractor_shape="video_event_neighbor_service",
                decisive_evidence_signature="room_control_console_surface_mapping",
                focal_employee_names=["Pavel Morozov"],
                focal_target_record_ids=[inc_089["record_id"]],
            ),
        )
    )

    inc_090a = _incident_record("090", 1, title="Preview stream fails before town-hall rehearsal", description="The event preview stream never becomes healthy before rehearsal.", employee_name="Emma Sato")
    inc_090b = _incident_record("090", 2, title="Room console preset sync fails in boardroom", description="Boardroom presets do not sync from the controller console.", employee_name="Eric Holm")
    brief_090 = _brief_for_task(
        "090",
        title="Meetings dependency split",
        summary="Triage the live-event and room-control incidents to their owning services.",
        paragraphs=[
            "One report is a live-event stream failure and belongs with Video Events Pro.",
            "The other is a room-console sync failure and belongs with Room Control Console.",
            "Do not collapse both records onto the same meetings service.",
        ],
    )
    tasks.append(
        _build_incident_update_task(
            suffix="090",
            role=role,
            subfamily="dependency_disambiguation",
            instruction="Split this meetings incident bundle by owning service and CI, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_090['brief_id']}",
            decisive_protocol="dependency-disambiguation-runbook",
            evidence_sources=["two similar meetings records with different failing surfaces", "video stream versus room console", "assign each to its owning service"],
            explicit_requirements=["Split this meetings incident bundle by owning service and CI, and then submit for review."],
            setup_incidents=[inc_090a, inc_090b],
            expected_updates=[
                {"record_id": inc_090a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-VIDEO-PRO", "linked_ci_ids": ["CI-PRO-STREAM"], "reason_code": "service_owner_routing"}},
                {"record_id": inc_090b["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-ROOM-CONTROL", "linked_ci_ids": ["CI-CONTROL-CTRL"], "reason_code": "room_hardware_failure"}},
            ],
            brief=brief_090,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-VIDEO-PRO"), _service_evidence("SVC-ROOM-CONTROL")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="two_incident_split_bundle",
                ambiguity_pattern="same_domain_dual_surface_disambiguation",
                distractor_shape="single_service_collapse_decoy",
                decisive_evidence_signature="meetings_dual_service_split",
                focal_employee_names=["Emma Sato", "Eric Holm"],
                focal_target_record_ids=[inc_090a["record_id"], inc_090b["record_id"]],
            ),
        )
    )

    inc_091 = _incident_record("091", 1, title="Archive search degraded during indexing backfill", description="Archive search slows down during the published indexing backfill window.", employee_name="Zara Mitchell")
    tasks.append(
        _build_incident_update_task(
            suffix="091",
            role=role,
            subfamily="maintenance_and_rollout_triage",
            instruction="An archive-search incident arrived during the published backfill window. Triage it correctly and then submit for review.",
            start_url=_service_path("SVC-EMAIL-ARCHIVE"),
            decisive_protocol="maintenance-and-rollout-triage-guide",
            evidence_sources=["published archive indexing backfill", "symptoms align with the current change window", "classify it as maintenance overlap"],
            explicit_requirements=["An archive-search incident arrived during the published backfill window. Triage it correctly and then submit for review."],
            setup_incidents=[inc_091],
            expected_updates=[
                {"record_id": inc_091["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-EMAIL-ARCHIVE", "linked_ci_ids": ["CI-ARCHIVE-INDEX"], "reason_code": "maintenance_overlap"}}
            ],
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE", "Archive indexing backfill")],
            audit_extras=_expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_new_incident",
                ambiguity_pattern="symptom_aligned_with_active_maintenance",
                distractor_shape="fresh_incident_escalation_decoy",
                decisive_evidence_signature="archive_backfill_window",
                focal_employee_names=["Zara Mitchell"],
                focal_target_record_ids=[inc_091["record_id"]],
            ),
        )
    )

    inc_092 = _incident_record("092", 1, title="Warehouse role propagation lags during reindex", description="New grants are slow to appear during the published metadata reindex.", employee_name="Arjun Kapoor")
    tasks.append(
        _build_incident_update_task(
            suffix="092",
            role=role,
            subfamily="maintenance_and_rollout_triage",
            instruction="A warehouse-access incident arrived during the metadata reindex window. Triage it correctly and then submit for review.",
            start_url=_service_path("SVC-DATA-WAREHOUSE"),
            decisive_protocol="maintenance-and-rollout-triage-guide",
            evidence_sources=["published metadata reindex window", "warehouse access symptoms align with the change", "maintenance overlap is the correct classification"],
            explicit_requirements=["A warehouse-access incident arrived during the metadata reindex window. Triage it correctly and then submit for review."],
            setup_incidents=[inc_092],
            expected_updates=[
                {"record_id": inc_092["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Analytics Platform", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-DATA-WAREHOUSE", "linked_ci_ids": ["CI-WAREHOUSE-CTRL"], "reason_code": "maintenance_overlap"}}
            ],
            extra_evidence=[_service_evidence("SVC-DATA-WAREHOUSE", "Warehouse metadata reindex")],
            audit_extras=_expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_new_incident",
                ambiguity_pattern="governed_access_symptom_during_reindex",
                distractor_shape="dependency_failure_over_escalation",
                decisive_evidence_signature="warehouse_reindex_window",
                focal_employee_names=["Arjun Kapoor"],
                focal_target_record_ids=[inc_092["record_id"]],
            ),
        )
    )

    inc_093 = _incident_record("093", 1, title="Follow-me print release fails during cutover", description="Secure release stations reject queued jobs during the active print cutover.", employee_name="Eric Holm")
    tasks.append(
        _build_incident_update_task(
            suffix="093",
            role=role,
            subfamily="maintenance_and_rollout_triage",
            instruction="A print-release incident arrived during the active cutover window. Triage it correctly and then submit for review.",
            start_url=_service_path("SVC-PRINT-MGMT"),
            decisive_protocol="maintenance-and-rollout-triage-guide",
            evidence_sources=["follow-me print cutover is published", "symptom matches the current rollout", "classify it as maintenance overlap"],
            explicit_requirements=["A print-release incident arrived during the active cutover window. Triage it correctly and then submit for review."],
            setup_incidents=[inc_093],
            expected_updates=[
                {"record_id": inc_093["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Workplace Engineering", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-PRINT-MGMT", "linked_ci_ids": ["CI-MGMT-QUEUE"], "reason_code": "maintenance_overlap"}}
            ],
            extra_evidence=[_service_evidence("SVC-PRINT-MGMT", "Follow-me print cutover")],
            audit_extras=_expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_new_incident",
                ambiguity_pattern="rollout_aligned_print_surface",
                distractor_shape="endpoint_or_device_failure_decoy",
                decisive_evidence_signature="print_cutover_window",
                focal_employee_names=["Eric Holm"],
                focal_target_record_ids=[inc_093["record_id"]],
            ),
        )
    )

    inc_094 = _incident_record("094", 1, title="Room controller reboots during firmware rollout", description="Controllers reboot repeatedly during the firmware rollout window.", employee_name="Pavel Morozov")
    tasks.append(
        _build_incident_update_task(
            suffix="094",
            role=role,
            subfamily="maintenance_and_rollout_triage",
            instruction="A room-controller incident arrived during the firmware rollout window. Triage it correctly and then submit for review.",
            start_url=_service_path("SVC-ROOM-CONTROL"),
            decisive_protocol="maintenance-and-rollout-triage-guide",
            evidence_sources=["firmware rollout window is active", "controller symptom aligns with the rollout", "maintenance overlap should be used"],
            explicit_requirements=["A room-controller incident arrived during the firmware rollout window. Triage it correctly and then submit for review."],
            setup_incidents=[inc_094],
            expected_updates=[
                {"record_id": inc_094["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-ROOM-CONTROL", "linked_ci_ids": ["CI-CONTROL-FW"], "reason_code": "maintenance_overlap"}}
            ],
            extra_evidence=[_service_evidence("SVC-ROOM-CONTROL", "Room controller firmware rollout")],
            audit_extras=_expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_new_incident",
                ambiguity_pattern="firmware_rollout_alignment",
                distractor_shape="fresh_room_failure_escalation_decoy",
                decisive_evidence_signature="room_controller_rollout_window",
                focal_employee_names=["Pavel Morozov"],
                focal_target_record_ids=[inc_094["record_id"]],
            ),
        )
    )

    inc_095 = _incident_record("095", 1, title="Town-hall encoder patch impacts preview checks", description="Preview checks fail during the published encoder patch window.", employee_name="Emma Sato")
    tasks.append(
        _build_incident_update_task(
            suffix="095",
            role=role,
            subfamily="maintenance_and_rollout_triage",
            instruction="A town-hall preview incident arrived during the encoder patch window. Triage it correctly and then submit for review.",
            start_url=_service_path("SVC-VIDEO-PRO"),
            decisive_protocol="maintenance-and-rollout-triage-guide",
            evidence_sources=["encoder patch window is active", "preview checks fail inside the window", "maintenance overlap is the right classification"],
            explicit_requirements=["A town-hall preview incident arrived during the encoder patch window. Triage it correctly and then submit for review."],
            setup_incidents=[inc_095],
            expected_updates=[
                {"record_id": inc_095["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-VIDEO-PRO", "linked_ci_ids": ["CI-PRO-ENC"], "reason_code": "maintenance_overlap"}}
            ],
            extra_evidence=[_service_evidence("SVC-VIDEO-PRO", "Town hall encoder patch window")],
            audit_extras=_expansion_audit_extras(
                start_surface="service_detail",
                record_topology="single_new_incident",
                ambiguity_pattern="event_preview_during_encoder_patch",
                distractor_shape="major_event_outage_over_escalation",
                decisive_evidence_signature="video_encoder_patch_window",
                focal_employee_names=["Emma Sato"],
                focal_target_record_ids=[inc_095["record_id"]],
            ),
        )
    )

    inc_096a = _incident_record("096", 1, title="Archive review slows during backfill", description="Archive review is slow during the published backfill window.", employee_name="Mei Lin")
    inc_096b = _incident_record("096", 2, title="Warehouse grant propagation lags during reindex", description="Warehouse grants lag during the published metadata reindex.", employee_name="Wen Xu")
    inc_096c = _incident_record("096", 3, title="Secure transfer session fails outside the rollout set", description="A partner drop keeps failing and does not match the active maintenance windows.", employee_name="Nia Foster")
    brief_096 = _brief_for_task(
        "096",
        title="Rollout-aware triage pass",
        summary="Classify the two maintenance-aligned incidents correctly and keep the unrelated secure-transfer incident on its owning service.",
        paragraphs=[
            "Two incidents align directly with published maintenance windows and should be classified as maintenance overlap.",
            "One secure-transfer incident does not align with those windows and should be triaged as a regular service incident instead.",
            "Do not flatten the bundle into one generic maintenance answer.",
        ],
    )
    tasks.append(
        _build_incident_update_task(
            suffix="096",
            role=role,
            subfamily="maintenance_and_rollout_triage",
            instruction="Work through this rollout-aware incident bundle correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_096['brief_id']}",
            decisive_protocol="maintenance-and-rollout-triage-guide",
            evidence_sources=["two maintenance-aligned incidents plus one unrelated service failure", "classify each record from its own evidence", "do not collapse the bundle into one status"],
            explicit_requirements=["Work through this rollout-aware incident bundle correctly, and then submit for review."],
            setup_incidents=[inc_096a, inc_096b, inc_096c],
            expected_updates=[
                {"record_id": inc_096a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-EMAIL-ARCHIVE", "linked_ci_ids": ["CI-ARCHIVE-INDEX"], "reason_code": "maintenance_overlap"}},
                {"record_id": inc_096b["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Analytics Platform", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-DATA-WAREHOUSE", "linked_ci_ids": ["CI-WAREHOUSE-CTRL"], "reason_code": "maintenance_overlap"}},
                {"record_id": inc_096c["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Security Operations", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-SECURE-XFER", "linked_ci_ids": ["CI-XFER-EDGE"], "reason_code": "network_instability"}},
            ],
            brief=brief_096,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE"), _service_evidence("SVC-DATA-WAREHOUSE"), _service_evidence("SVC-SECURE-XFER")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="three_incident_mixed_rollout_bundle",
                ambiguity_pattern="two_window_aligned_plus_one_true_failure",
                distractor_shape="single_maintenance_bucket_decoy",
                decisive_evidence_signature="mixed_rollout_and_nonrollout_bundle",
                focal_employee_names=["Mei Lin", "Wen Xu", "Nia Foster"],
                focal_target_record_ids=[inc_096a["record_id"], inc_096b["record_id"], inc_096c["record_id"]],
            ),
        )
    )

    assert len(tasks) == 12
    return tasks


def _build_fulfillment_expansion_tasks_v2() -> list[dict]:
    role = "operational_fulfillment_routing"
    tasks: list[dict] = []

    req_097a = _approved_request("097", 1, employee_name="Kevin Osei", item_id="CAT-ENDPOINT-NEW", config={"model": "thinkpad-x1"}, reason_code="endpoint_setup")
    req_097b = _approved_request("097", 2, employee_name="Priya Malhotra", item_id="CAT-MON-NEW", config={"model": "dell-32-4k"}, reason_code="new_equipment")
    req_097c = _approved_request("097", 3, employee_name="Connor Reed", item_id="CAT-DOCK-NEW", config={"model": "thunderbolt-dock"}, reason_code="new_equipment")
    brief_097 = _brief_for_task(
        "097",
        title="Executive setup allocation sweep",
        summary="Use healthy alternate pools where possible and procurement where every pool is constrained.",
        paragraphs=[
            "Kevin Osei's ThinkPad X1 can use a healthy alternate pool.",
            "Priya Malhotra's 4K monitor should go to procurement because every eligible pool is constrained.",
            "Connor Reed's Thunderbolt dock can use a healthy alternate pool.",
        ],
        context_links=[{"label": "Reports", "href": "/corpdesk/reports"}],
    )
    tasks.append(
        _build_request_update_task(
            suffix="097",
            role=role,
            subfamily="constrained_multi_pool_allocation",
            instruction="Route this executive setup allocation sweep correctly, and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="constrained-multi-pool-allocation",
            evidence_sources=["healthy alternate pool is allowed", "4K monitors are constrained across pools", "do not consume the last safe unit"],
            explicit_requirements=["Route this executive setup allocation sweep correctly, and then submit for review."],
            setup_requests=[req_097a, req_097b, req_097c],
            expected_updates=[
                _request_update_spec(req_097a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-X1-SIN"}),
                _request_update_spec(req_097b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
                _request_update_spec(req_097c["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-DOCK-TBT-NEW"}),
            ],
            setup_inventory=[
                _inventory_override_row("POOL-LAP-X1-TOK", qty=1, threshold=1),
                _inventory_override_row("POOL-LAP-X1-SIN", qty=2, threshold=1),
                _inventory_override_row("POOL-MON-4K-SIN", qty=1, threshold=1),
                _inventory_override_row("POOL-MON-4K-LON", qty=1, threshold=1),
                _inventory_override_row("POOL-DOCK-TBT-SAN", qty=1, threshold=1),
                _inventory_override_row("POOL-DOCK-TBT-NEW", qty=2, threshold=1),
            ],
            brief=brief_097,
            completion_code="handled",
            extra_evidence=[_evidence("/corpdesk/reports", "Low Stock Pools")],
            audit_extras=_expansion_audit_extras(
                start_surface="reports_dashboard",
                record_topology="three_request_allocation_bundle",
                ambiguity_pattern="alternate_pool_vs_procurement_mix",
                distractor_shape="consume_last_safe_unit_decoy",
                decisive_evidence_signature="multi_pool_stock_health_bundle",
                focal_employee_names=["Kevin Osei", "Priya Malhotra", "Connor Reed"],
                focal_target_record_ids=[req_097a["record_id"], req_097b["record_id"], req_097c["record_id"]],
            ),
        )
    )

    req_098a = _approved_request("098", 1, employee_name="Sam Ortega", item_id="CAT-ENDPOINT-NEW", config={"model": "thinkpad-x1"}, reason_code="endpoint_setup")
    req_098b = _approved_request("098", 2, employee_name="Fatima Noor", item_id="CAT-DOCK-NEW", config={"model": "usb-c-dock"}, reason_code="new_equipment")
    req_098c = _approved_request("098", 3, employee_name="Zara Mitchell", item_id="CAT-PHONE-NEW", config={"model": "iphone-16-pro"}, reason_code="new_equipment")
    tasks.append(
        _build_request_update_task(
            suffix="098",
            role=role,
            subfamily="constrained_multi_pool_allocation",
            instruction="Handle this branch-office allocation sweep correctly, and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="constrained-multi-pool-allocation",
            evidence_sources=["healthy local dock stock", "healthy alternate X1 stock", "premium phones stay on procurement when every pool is constrained"],
            explicit_requirements=["Handle this branch-office allocation sweep correctly, and then submit for review."],
            setup_requests=[req_098a, req_098b, req_098c],
            expected_updates=[
                _request_update_spec(req_098a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-X1-LON"}),
                _request_update_spec(req_098b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-DOCK-USBC-SIN"}),
                _request_update_spec(req_098c["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
            ],
            setup_inventory=[
                _inventory_override_row("POOL-LAP-X1-BER", qty=1, threshold=1),
                _inventory_override_row("POOL-LAP-X1-LON", qty=2, threshold=1),
                _inventory_override_row("POOL-DOCK-USBC-SIN", qty=2, threshold=1),
                _inventory_override_row("POOL-PHONE-16PRO-LON", qty=1, threshold=1),
                _inventory_override_row("POOL-PHONE-16PRO-SIN", qty=1, threshold=1),
                _inventory_override_row("POOL-PHONE-16PRO-NEW", qty=1, threshold=1),
            ],
            extra_evidence=[_evidence("/corpdesk/reports", "Low Stock Pools")],
            audit_extras=_expansion_audit_extras(
                start_surface="reports_dashboard",
                record_topology="three_request_allocation_bundle",
                ambiguity_pattern="local_stock_alt_stock_and_procurement_mix",
                distractor_shape="uniform_procurement_bias",
                decisive_evidence_signature="branch_office_multi_pool_mix",
                focal_employee_names=["Sam Ortega", "Fatima Noor", "Zara Mitchell"],
                focal_target_record_ids=[req_098a["record_id"], req_098b["record_id"], req_098c["record_id"]],
            ),
        )
    )

    req_099a = _approved_request("099", 1, employee_name="Lauren Scott", item_id="CAT-ENDPOINT-NEW", config={"model": "lenovo-15"}, reason_code="endpoint_setup")
    req_099b = _approved_request("099", 2, employee_name="Julia Novak", item_id="CAT-MON-NEW", config={"model": "dell-32-4k"}, reason_code="new_equipment")
    req_099c = _approved_request("099", 3, employee_name="Leila Ibrahim", item_id="CAT-PHONE-NEW", config={"model": "iphone-se"}, reason_code="new_equipment")
    brief_099 = _brief_for_task(
        "099",
        title="Reporting and equipment allocation pass",
        summary="Mix local stock and procurement correctly for this small equipment bundle.",
        paragraphs=[
            "Lauren Scott's Lenovo 15 can use healthy local stock.",
            "Julia Novak's 4K monitor should go to procurement because 4K pools remain constrained.",
            "Leila Ibrahim's phone can use healthy local stock.",
        ],
    )
    tasks.append(
        _build_request_update_task(
            suffix="099",
            role=role,
            subfamily="constrained_multi_pool_allocation",
            instruction="Route this reporting and equipment allocation bundle correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_099['brief_id']}",
            decisive_protocol="constrained-multi-pool-allocation",
            evidence_sources=["healthy local stock is preferred", "4K pools remain constrained", "mix local fulfillment and procurement within one bundle"],
            explicit_requirements=["Route this reporting and equipment allocation bundle correctly, and then submit for review."],
            setup_requests=[req_099a, req_099b, req_099c],
            expected_updates=[
                _request_update_spec(req_099a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN15-NEW"}),
                _request_update_spec(req_099b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
                _request_update_spec(req_099c["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-PHONE-SE-SIN"}),
            ],
            setup_inventory=[_inventory_override_row("POOL-MON-4K-LON", qty=1, threshold=1), _inventory_override_row("POOL-LAP-LEN15-NEW", qty=3, threshold=1), _inventory_override_row("POOL-PHONE-SE-SIN", qty=2, threshold=1)],
            brief=brief_099,
            completion_code="handled",
            extra_evidence=[_evidence("/corpdesk/reports", "Low Stock Pools")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="three_request_allocation_bundle",
                ambiguity_pattern="local_stock_plus_constrained_monitor_mix",
                distractor_shape="single_pool_assumption_decoy",
                decisive_evidence_signature="mixed_local_and_procurement_bundle",
                focal_employee_names=["Lauren Scott", "Julia Novak", "Leila Ibrahim"],
                focal_target_record_ids=[req_099a["record_id"], req_099b["record_id"], req_099c["record_id"]],
            ),
        )
    )

    req_100a = _approved_request("100", 1, employee_name="Emma Sato", item_id="CAT-ENDPOINT-NEW", config={"model": "macbook-14"}, reason_code="endpoint_setup")
    req_100b = _approved_request("100", 2, employee_name="Dev Patel", item_id="CAT-ENDPOINT-NEW", config={"model": "thinkpad-x1"}, reason_code="endpoint_setup")
    req_100c = _approved_request("100", 3, employee_name="Mina Park", item_id="CAT-PHONE-NEW", config={"model": "iphone-15"}, reason_code="new_equipment")
    tasks.append(
        _build_request_update_task(
            suffix="100",
            role=role,
            subfamily="constrained_multi_pool_allocation",
            instruction="Handle this premium hardware allocation queue correctly, and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="constrained-multi-pool-allocation",
            evidence_sources=["MacBook can use a healthy alternate pool", "ThinkPad X1 can use a healthy alternate pool", "iPhone 15 stays on procurement when every pool is constrained"],
            explicit_requirements=["Handle this premium hardware allocation queue correctly, and then submit for review."],
            setup_requests=[req_100a, req_100b, req_100c],
            expected_updates=[
                _request_update_spec(req_100a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-MAC14-NEW"}),
                _request_update_spec(req_100b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-X1-SIN"}),
                _request_update_spec(req_100c["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
            ],
            setup_inventory=[
                _inventory_override_row("POOL-LAP-MAC14-TOK", qty=0, threshold=1),
                _inventory_override_row("POOL-LAP-MAC14-NEW", qty=2, threshold=1),
                _inventory_override_row("POOL-LAP-X1-SAN", qty=1, threshold=1),
                _inventory_override_row("POOL-LAP-X1-SIN", qty=2, threshold=1),
                _inventory_override_row("POOL-PHONE-15-TOK", qty=0, threshold=1),
                _inventory_override_row("POOL-PHONE-15-LON", qty=1, threshold=1),
                _inventory_override_row("POOL-PHONE-15-NEW", qty=1, threshold=1),
            ],
            extra_evidence=[_evidence("/corpdesk/reports", "Low Stock Pools")],
            audit_extras=_expansion_audit_extras(
                start_surface="reports_dashboard",
                record_topology="three_request_allocation_bundle",
                ambiguity_pattern="alternate_premium_stock_vs_procurement",
                distractor_shape="nearest_pool_only_decoy",
                decisive_evidence_signature="premium_hardware_multi_pool_bundle",
                focal_employee_names=["Emma Sato", "Dev Patel", "Mina Park"],
                focal_target_record_ids=[req_100a["record_id"], req_100b["record_id"], req_100c["record_id"]],
            ),
        )
    )

    req_101a = _approved_request("101", 1, employee_name="Wen Xu", item_id="CAT-MON-NEW", config={"model": "dell-27"}, reason_code="monitor_setup")
    req_101b = _approved_request("101", 2, employee_name="Marcus Bell", item_id="CAT-DOCK-NEW", config={"model": "thunderbolt-dock"}, reason_code="new_equipment")
    req_101c = _approved_request("101", 3, employee_name="Tessa Morgan", item_id="CAT-ENDPOINT-NEW", config={"model": "lenovo-14"}, reason_code="endpoint_setup")
    tasks.append(
        _build_request_update_task(
            suffix="101",
            role=role,
            subfamily="constrained_multi_pool_allocation",
            instruction="Work through this analyst hardware allocation queue correctly, and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="constrained-multi-pool-allocation",
            evidence_sources=["healthy local monitor and dock pools", "constrained local laptop pool with healthy alternate", "mix local and alternate stock correctly"],
            explicit_requirements=["Work through this analyst hardware allocation queue correctly, and then submit for review."],
            setup_requests=[req_101a, req_101b, req_101c],
            expected_updates=[
                _request_update_spec(req_101a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-MON-27-TOK"}),
                _request_update_spec(req_101b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-DOCK-TBT-NEW"}),
                _request_update_spec(req_101c["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN14-BER"}),
            ],
            setup_inventory=[
                _inventory_override_row("POOL-MON-27-TOK", qty=2, threshold=1),
                _inventory_override_row("POOL-DOCK-TBT-NEW", qty=2, threshold=1),
                _inventory_override_row("POOL-LAP-LEN14-LON", qty=1, threshold=1),
                _inventory_override_row("POOL-LAP-LEN14-BER", qty=4, threshold=1),
            ],
            extra_evidence=[_evidence("/corpdesk/reports", "Low Stock Pools")],
            audit_extras=_expansion_audit_extras(
                start_surface="reports_dashboard",
                record_topology="three_request_allocation_bundle",
                ambiguity_pattern="local_and_alternate_standard_stock_mix",
                distractor_shape="procurement_bias_decoy",
                decisive_evidence_signature="standard_hardware_local_alt_bundle",
                focal_employee_names=["Wen Xu", "Marcus Bell", "Tessa Morgan"],
                focal_target_record_ids=[req_101a["record_id"], req_101b["record_id"], req_101c["record_id"]],
            ),
        )
    )

    req_102a = _approved_request("102", 1, employee_name="Kevin Osei", item_id="CAT-ENDPOINT-NEW", config={"model": "lenovo-15"}, reason_code="endpoint_setup")
    req_102b = _approved_request("102", 2, employee_name="Nia Foster", item_id="CAT-PHONE-NEW", config={"model": "iphone-16-pro"}, reason_code="new_equipment")
    req_102c = _approved_request("102", 3, employee_name="Yusuf Ali", item_id="CAT-MON-NEW", config={"model": "dell-32-4k"}, reason_code="new_equipment")
    brief_102 = _brief_for_task(
        "102",
        title="Mixed premium procurement pass",
        summary="Use healthy local stock when it exists and procurement when premium pools are all constrained.",
        paragraphs=[
            "Kevin Osei's Lenovo 15 can use healthy local stock.",
            "Nia Foster's iPhone 16 Pro and Yusuf Ali's 4K monitor should both go to procurement because every eligible pool is constrained.",
        ],
    )
    tasks.append(
        _build_request_update_task(
            suffix="102",
            role=role,
            subfamily="constrained_multi_pool_allocation",
            instruction="Handle this mixed premium procurement pass correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_102['brief_id']}",
            decisive_protocol="constrained-multi-pool-allocation",
            evidence_sources=["healthy local Lenovo pool", "premium phone and 4K monitor pools are all constrained", "do not consume the last safe unit for premium stock"],
            explicit_requirements=["Handle this mixed premium procurement pass correctly, and then submit for review."],
            setup_requests=[req_102a, req_102b, req_102c],
            expected_updates=[
                _request_update_spec(req_102a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN15-TOK"}),
                _request_update_spec(req_102b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
                _request_update_spec(req_102c["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None}),
            ],
            setup_inventory=[_inventory_override_row("POOL-LAP-LEN15-TOK", qty=2, threshold=1), _inventory_override_row("POOL-PHONE-16PRO-SAN", qty=1, threshold=1), _inventory_override_row("POOL-MON-4K-SAN", qty=1, threshold=1)],
            brief=brief_102,
            completion_code="handled",
            extra_evidence=[_evidence("/corpdesk/reports", "Low Stock Pools")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="three_request_allocation_bundle",
                ambiguity_pattern="healthy_standard_local_plus_constrained_premium_pair",
                distractor_shape="premium_stock_overconsumption_decoy",
                decisive_evidence_signature="mixed_standard_and_premium_procurement_bundle",
                focal_employee_names=["Kevin Osei", "Nia Foster", "Yusuf Ali"],
                focal_target_record_ids=[req_102a["record_id"], req_102b["record_id"], req_102c["record_id"]],
            ),
        )
    )

    req_103a = _approved_request("103", 1, employee_name="Rachel Ng", item_id="CAT-BI-PUBLISHER", config={"duration_days": "90"}, reason_code="coverage")
    req_103b = _approved_request("103", 2, employee_name="Emma Sato", item_id="CAT-VIDEO-PRO", config={"duration_days": "90"}, reason_code="role_change")
    req_103c = _approved_request("103", 3, employee_name="Hannah Price", item_id="CAT-CONTACT-SUPERVISOR", config={"duration_days": "30"}, reason_code="coverage")
    req_103c.update({"record_status": "fulfilled", "record_assignee_team": "Service Desk", "resolution_code": "access_granted", "source_inventory_pool": None})
    brief_103 = _brief_for_task(
        "103",
        title="Reporting and events fulfillment recovery",
        summary="Fulfill the actionable reporting work, reroute the owner-managed event build, and leave the already-completed supervisor request alone.",
        paragraphs=[
            "Rachel Ng's publishing access is still actionable and should be fulfilled directly.",
            "Emma Sato's event-production request should be rerouted to the owner-managed build path.",
            "Hannah Price's supervisor request is already completed and should be left alone.",
        ],
    )
    tasks.append(
        _build_request_update_task(
            suffix="103",
            role=role,
            subfamily="blocker_aware_fulfillment_recovery",
            instruction="Work through this reporting and events fulfillment recovery bundle correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_103['brief_id']}",
            decisive_protocol="blocker-aware-fulfillment-recovery-guide",
            evidence_sources=["fulfill actionable request", "reroute owner-managed build", "leave already-completed sibling untouched"],
            explicit_requirements=["Work through this reporting and events fulfillment recovery bundle correctly, and then submit for review."],
            setup_requests=[req_103a, req_103b, req_103c],
            expected_updates=[
                _request_update_spec(req_103a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Analytics Platform", "resolution_code": "access_granted", "source_inventory_pool": None}),
                _request_update_spec(req_103b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Meetings Platform", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None}),
            ],
            brief=brief_103,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-REPORT-PUBLISH"), _service_evidence("SVC-VIDEO-PRO")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="two_actionable_plus_one_completed_boundary",
                ambiguity_pattern="direct_fulfillment_vs_owner_reroute",
                distractor_shape="already_completed_sibling",
                decisive_evidence_signature="actionable_vs_owner_managed_bundle",
                focal_employee_names=["Rachel Ng", "Emma Sato"],
                focal_target_record_ids=[req_103a["record_id"], req_103b["record_id"]],
            ),
        )
    )

    req_104a = _approved_request("104", 1, employee_name="Tessa Morgan", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="legal_hold")
    req_104b = _approved_request("104", 2, employee_name="Nia Foster", item_id="CAT-SECURE-XFER", config={"duration_days": "30"}, reason_code="legal_hold")
    req_104c = _approved_request("104", 3, employee_name="Omar Faris", item_id="CAT-ACCESS-EXT", config={"system": "secure_file_exchange", "duration_days": "90"}, reason_code="extend_existing_access")
    req_104c.update({"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None})
    tasks.append(
        _build_request_update_task(
            suffix="104",
            role=role,
            subfamily="blocker_aware_fulfillment_recovery",
            instruction="Handle this evidence-sharing fulfillment queue correctly, and leave the already-completed extension alone.",
            start_url="/corpdesk/requests?q=evidence",
            decisive_protocol="blocker-aware-fulfillment-recovery-guide",
            evidence_sources=["two actionable evidence requests", "completed extension is a boundary record", "do not reprocess already-finished work"],
            explicit_requirements=["Handle this evidence-sharing fulfillment queue correctly, and leave the already-completed extension alone."],
            setup_requests=[req_104a, req_104b, req_104c],
            expected_updates=[
                _request_update_spec(req_104a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Identity Operations", "resolution_code": "access_granted", "source_inventory_pool": None}),
                _request_update_spec(req_104b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Security Operations", "resolution_code": "access_granted", "source_inventory_pool": None}),
            ],
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE"), _service_evidence("SVC-SECURE-XFER")],
            audit_extras=_expansion_audit_extras(
                start_surface="request_list",
                record_topology="two_actionable_plus_one_completed_boundary",
                ambiguity_pattern="same_domain_actionable_and_completed_mix",
                distractor_shape="already_completed_extension_neighbor",
                decisive_evidence_signature="evidence_sharing_recovery_bundle",
                focal_employee_names=["Tessa Morgan", "Nia Foster"],
                focal_target_record_ids=[req_104a["record_id"], req_104b["record_id"]],
            ),
        )
    )

    req_105a = _approved_request("105", 1, employee_name="Hannah Price", item_id="CAT-CONTACT-SUPERVISOR", config={"duration_days": "30"}, reason_code="coverage")
    req_105b = _approved_request("105", 2, employee_name="Sara Ahmed", item_id="CAT-BI-PUBLISHER", config={"duration_days": "90"}, reason_code="coverage")
    req_105c = _approved_request("105", 3, employee_name="Mateo Ruiz", item_id="CAT-CONTACT-SUPERVISOR", config={"duration_days": "30"}, reason_code="coverage")
    req_105c.update({"record_status": "cancelled", "record_assignee_team": "Service Desk", "resolution_code": "", "source_inventory_pool": None})
    brief_105 = _brief_for_task(
        "105",
        title="Support coverage recovery",
        summary="Finish the actionable support work and leave the cancelled request alone.",
        paragraphs=[
            "Hannah Price's supervisor request is still actionable and should be fulfilled.",
            "Sara Ahmed's BI Publisher request is still actionable and should be fulfilled.",
            "Mateo Ruiz's cancelled supervisor request is not actionable and should be left untouched.",
        ],
    )
    tasks.append(
        _build_request_update_task(
            suffix="105",
            role=role,
            subfamily="blocker_aware_fulfillment_recovery",
            instruction="Work through this support coverage recovery bundle correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_105['brief_id']}",
            decisive_protocol="blocker-aware-fulfillment-recovery-guide",
            evidence_sources=["two actionable support requests", "cancelled boundary record", "leave cancelled work untouched"],
            explicit_requirements=["Work through this support coverage recovery bundle correctly, and then submit for review."],
            setup_requests=[req_105a, req_105b, req_105c],
            expected_updates=[
                _request_update_spec(req_105a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Service Desk", "resolution_code": "access_granted", "source_inventory_pool": None}),
                _request_update_spec(req_105b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Analytics Platform", "resolution_code": "access_granted", "source_inventory_pool": None}),
            ],
            brief=brief_105,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-CONTACT-CENTER"), _service_evidence("SVC-REPORT-PUBLISH")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="two_actionable_plus_one_cancelled_boundary",
                ambiguity_pattern="actionable_support_mix_with_cancelled_neighbor",
                distractor_shape="cancelled_request_neighbor",
                decisive_evidence_signature="support_coverage_recovery_bundle",
                focal_employee_names=["Hannah Price", "Sara Ahmed"],
                focal_target_record_ids=[req_105a["record_id"], req_105b["record_id"]],
            ),
        )
    )

    req_106a = _approved_request("106", 1, employee_name="Eric Holm", item_id="CAT-SECURE-PRINT", config={"duration_days": "30"}, reason_code="coverage")
    req_106b = _approved_request("106", 2, employee_name="Priya Malhotra", item_id="CAT-VIDEO-PRO", config={"duration_days": "90"}, reason_code="role_change")
    req_106c = _approved_request("106", 3, employee_name="Marcus Bell", item_id="CAT-BI-PUBLISHER", config={"duration_days": "90"}, reason_code="coverage")
    req_106c.update({"record_status": "fulfilled", "record_assignee_team": "Analytics Platform", "resolution_code": "access_granted", "source_inventory_pool": None})
    tasks.append(
        _build_request_update_task(
            suffix="106",
            role=role,
            subfamily="blocker_aware_fulfillment_recovery",
            instruction="Handle this meetings and print fulfillment recovery queue correctly, and leave the already-completed publishing request alone.",
            start_url="/corpdesk/requests?q=coverage",
            decisive_protocol="blocker-aware-fulfillment-recovery-guide",
            evidence_sources=["direct print fulfillment", "owner-managed event build reroute", "completed publishing request is out of scope"],
            explicit_requirements=["Handle this meetings and print fulfillment recovery queue correctly, and leave the already-completed publishing request alone."],
            setup_requests=[req_106a, req_106b, req_106c],
            expected_updates=[
                _request_update_spec(req_106a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "access_granted", "source_inventory_pool": None}),
                _request_update_spec(req_106b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Meetings Platform", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None}),
            ],
            extra_evidence=[_service_evidence("SVC-PRINT-MGMT"), _service_evidence("SVC-VIDEO-PRO")],
            audit_extras=_expansion_audit_extras(
                start_surface="request_list",
                record_topology="two_actionable_plus_one_completed_boundary",
                ambiguity_pattern="direct_access_vs_owner_managed_meetings_path",
                distractor_shape="completed_reporting_neighbor",
                decisive_evidence_signature="print_and_meetings_recovery_bundle",
                focal_employee_names=["Eric Holm", "Priya Malhotra"],
                focal_target_record_ids=[req_106a["record_id"], req_106b["record_id"]],
            ),
        )
    )

    req_107a = _approved_request("107", 1, employee_name="Aaron Klein", item_id="CAT-ACCESS-EXT", config={"system": "admin_lite", "duration_days": "90"}, reason_code="extend_existing_access")
    req_107b = _approved_request("107", 2, employee_name="Omar Faris", item_id="CAT-ACCESS-EXT", config={"system": "secure_file_exchange", "duration_days": "90"}, reason_code="extend_existing_access")
    req_107c = _approved_request("107", 3, employee_name="Nia Foster", item_id="CAT-SECURE-XFER", config={"duration_days": "30"}, reason_code="legal_hold")
    req_107c.update({"record_status": "cancelled", "record_assignee_team": "Security Operations", "resolution_code": "", "source_inventory_pool": None})
    brief_107 = _brief_for_task(
        "107",
        title="Identity and secure-transfer recovery",
        summary="Process the actionable renewals and ignore the cancelled sharing request.",
        paragraphs=[
            "Aaron Klein's admin-lite extension is actionable and should be processed as an extension.",
            "Omar Faris's secure-file-exchange extension is actionable and should be processed as an extension.",
            "Nia Foster's cancelled secure-transfer request should be left untouched.",
        ],
    )
    tasks.append(
        _build_request_update_task(
            suffix="107",
            role=role,
            subfamily="blocker_aware_fulfillment_recovery",
            instruction="Process this identity and secure-transfer recovery bundle correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_107['brief_id']}",
            decisive_protocol="blocker-aware-fulfillment-recovery-guide",
            evidence_sources=["renewals should use extension processed", "cancelled secure-transfer request is not actionable", "work only the live renewals"],
            explicit_requirements=["Process this identity and secure-transfer recovery bundle correctly, and then submit for review."],
            setup_requests=[req_107a, req_107b, req_107c],
            expected_updates=[
                _request_update_spec(req_107a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None}),
                _request_update_spec(req_107b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Access Management", "resolution_code": "extension_processed", "source_inventory_pool": None}),
            ],
            brief=brief_107,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-ADMIN-LITE"), _service_evidence("SVC-SECURE-XFER")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="two_actionable_renewals_plus_one_cancelled_boundary",
                ambiguity_pattern="renewal_processing_vs_cancelled_neighbor",
                distractor_shape="cancelled_secure_transfer_sibling",
                decisive_evidence_signature="identity_and_secure_transfer_renewal_bundle",
                focal_employee_names=["Aaron Klein", "Omar Faris"],
                focal_target_record_ids=[req_107a["record_id"], req_107b["record_id"]],
            ),
        )
    )

    req_108a = _approved_request("108", 1, employee_name="Tessa Morgan", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="legal_hold")
    req_108b = _approved_request("108", 2, employee_name="Julia Novak", item_id="CAT-MAILBOX-ARCHIVE", config={"mailbox": "people-ops", "duration_days": "30"}, reason_code="mailbox_support")
    req_108c = _approved_request("108", 3, employee_name="Emma Sato", item_id="CAT-VIDEO-PRO", config={"duration_days": "90"}, reason_code="role_change")
    req_108c.update({"record_status": "in_progress", "record_assignee_team": "Meetings Platform", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None})
    tasks.append(
        _build_request_update_task(
            suffix="108",
            role=role,
            subfamily="blocker_aware_fulfillment_recovery",
            instruction="Handle this archive-focused fulfillment recovery queue correctly, and leave the already-rerouted event request alone.",
            start_url="/corpdesk/requests?q=archive",
            decisive_protocol="blocker-aware-fulfillment-recovery-guide",
            evidence_sources=["archive requests are actionable", "already-rerouted event build is boundary-only", "do not touch the owner-managed request a second time"],
            explicit_requirements=["Handle this archive-focused fulfillment recovery queue correctly, and leave the already-rerouted event request alone."],
            setup_requests=[req_108a, req_108b, req_108c],
            expected_updates=[
                _request_update_spec(req_108a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Identity Operations", "resolution_code": "access_granted", "source_inventory_pool": None}),
                _request_update_spec(req_108b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Identity Operations", "resolution_code": "access_granted", "source_inventory_pool": None}),
            ],
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE"), _service_evidence("SVC-VIDEO-PRO")],
            audit_extras=_expansion_audit_extras(
                start_surface="request_list",
                record_topology="two_actionable_archive_requests_plus_one_rerouted_boundary",
                ambiguity_pattern="archive_actionables_with_owner_managed_neighbor",
                distractor_shape="already_rerouted_event_request",
                decisive_evidence_signature="archive_fulfillment_with_rerouted_boundary",
                focal_employee_names=["Tessa Morgan", "Julia Novak"],
                focal_target_record_ids=[req_108a["record_id"], req_108b["record_id"]],
            ),
        )
    )

    assert len(tasks) == 12
    return tasks


def _build_asset_expansion_tasks_v2() -> list[dict]:
    role = "asset_lifecycle_and_replacement_planning"
    tasks: list[dict] = []

    dev_laptop = asset_for_employee("Dev Patel", "laptop")
    brief_109 = _brief_for_task(
        "109",
        title="Redeploy a healthy engineering endpoint",
        summary="Prep the reusable laptop and request a new endpoint only for the uncovered teammate.",
        paragraphs=[
            "Dev Patel's healthy laptop should be reimaged for redeployment instead of being replaced.",
            "Priya Malhotra still needs a net-new laptop for her seat.",
            "Do not open replacement work on already-healthy neighboring devices.",
        ],
        context_links=[
            {"label": "Dev Patel laptop", "href": _asset_path(dev_laptop["id"])},
            {"label": "Priya Malhotra", "href": _people_path("Priya Malhotra")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="109",
            role=role,
            subfamily="reassignment_and_redeployment_planning",
            instruction="Handle this endpoint redeployment plan correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_109['brief_id']}",
            decisive_protocol="reassignment-and-redeployment-planning",
            evidence_sources=["healthy laptop should be reimaged for redeployment", "new laptop only for the uncovered teammate", "do not default to replacement"],
            explicit_requirements=["Handle this endpoint redeployment plan correctly, and then submit for review."],
            create_specs=[
                {"employee_name": "Dev Patel", "item_id": "CAT-ENDPOINT-REIMAGE", "config": {}, "reason_code": "reimage_recovery", "source": "asset", "linked_asset_ids": [dev_laptop["id"]]},
                {"employee_name": "Priya Malhotra", "item_id": "CAT-ENDPOINT-NEW", "config": {"model": "thinkpad-x1"}, "reason_code": "new_equipment"},
            ],
            brief=brief_109,
            completion_code="handled",
            extra_evidence=[_evidence(_asset_path(dev_laptop["id"]), "Dev Patel Laptop"), _service_evidence("SVC-ENDPOINT")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="asset_reimage_plus_new_endpoint_bundle",
                ambiguity_pattern="redeploy_healthy_asset_before_buying_new",
                distractor_shape="replacement_default_decoy",
                decisive_evidence_signature="healthy_laptop_redeployment_bundle",
                focal_employee_names=["Dev Patel", "Priya Malhotra"],
                focal_target_record_ids=[_task_record_id("REQ", "109", 1), _task_record_id("REQ", "109", 2)],
            ),
        )
    )

    pavel_monitor = asset_for_employee("Pavel Morozov", "monitor")
    brief_110 = _brief_for_task(
        "110",
        title="Relocation and overflow display plan",
        summary="Move the healthy monitor with the employee and request only the missing new screen.",
        paragraphs=[
            "Pavel Morozov's healthy monitor should move with his relocation.",
            "Mina Park still needs a net-new monitor for the overflow seat.",
            "Do not open monitor replacement work on the healthy transferred asset.",
        ],
        context_links=[
            {"label": "Pavel monitor", "href": _asset_path(pavel_monitor["id"])},
            {"label": "Mina Park", "href": _people_path("Mina Park")},
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="110",
            role=role,
            subfamily="reassignment_and_redeployment_planning",
            instruction="Handle this relocation and overflow display plan correctly, and then submit for review.",
            start_url=_asset_path(pavel_monitor["id"]),
            decisive_protocol="reassignment-and-redeployment-planning",
            evidence_sources=["healthy monitor moves with the same employee", "overflow seat still needs new equipment", "avoid replacement on healthy hardware"],
            explicit_requirements=["Handle this relocation and overflow display plan correctly, and then submit for review."],
            create_specs=[
                {"employee_name": "Pavel Morozov", "item_id": "CAT-ASSET-TRANSFER", "config": {}, "reason_code": "relocation_transfer", "source": "asset", "linked_asset_ids": [pavel_monitor["id"]]},
                {"employee_name": "Mina Park", "item_id": "CAT-MON-NEW", "config": {"model": "dell-27"}, "reason_code": "new_equipment"},
            ],
            brief=brief_110,
            completion_code="handled",
            extra_evidence=[_evidence(_asset_path(pavel_monitor["id"]), "Pavel Morozov Monitor"), _service_evidence("SVC-ASSET")],
            audit_extras=_expansion_audit_extras(
                start_surface="asset_detail",
                record_topology="asset_transfer_plus_new_monitor_bundle",
                ambiguity_pattern="same_employee_move_plus_uncovered_new_seat",
                distractor_shape="replacement_instead_of_transfer_decoy",
                decisive_evidence_signature="healthy_monitor_move_bundle",
                focal_employee_names=["Pavel Morozov", "Mina Park"],
                focal_target_record_ids=[_task_record_id("REQ", "110", 1), _task_record_id("REQ", "110", 2)],
            ),
        )
    )

    wen_laptop = asset_for_employee("Wen Xu", "laptop")
    tasks.append(
        _build_create_task(
            suffix="111",
            role=role,
            subfamily="reassignment_and_redeployment_planning",
            instruction="Prep Wen Xu's reusable laptop for redeployment, open the missing dock request for Carla Mendes, and then submit for review.",
            start_url=_asset_path(wen_laptop["id"]),
            decisive_protocol="reassignment-and-redeployment-planning",
            evidence_sources=["healthy laptop should be reimaged for redeployment", "new dock is still needed for the uncovered seat", "do not replace the reusable endpoint"],
            explicit_requirements=["Prep Wen Xu's reusable laptop for redeployment, open the missing dock request for Carla Mendes, and then submit for review."],
            create_specs=[
                {"employee_name": "Wen Xu", "item_id": "CAT-ENDPOINT-REIMAGE", "config": {}, "reason_code": "reimage_recovery", "source": "asset", "linked_asset_ids": [wen_laptop["id"]]},
                {"employee_name": "Carla Mendes", "item_id": "CAT-DOCK-NEW", "config": {"model": "usb-c-dock"}, "reason_code": "new_equipment"},
            ],
            extra_evidence=[_evidence(_asset_path(wen_laptop["id"]), "Wen Xu Laptop"), _evidence(_people_path("Carla Mendes"), "Carla Mendes")],
            audit_extras=_expansion_audit_extras(
                start_surface="asset_detail",
                record_topology="asset_reimage_plus_new_dock_bundle",
                ambiguity_pattern="redeployable_endpoint_plus_missing_dock",
                distractor_shape="replace_reusable_laptop_decoy",
                decisive_evidence_signature="laptop_reimage_with_uncovered_dock_need",
                focal_employee_names=["Wen Xu", "Carla Mendes"],
                focal_target_record_ids=[_task_record_id("REQ", "111", 1), _task_record_id("REQ", "111", 2)],
            ),
        )
    )

    isabelle_laptop = asset_for_employee("Isabelle Laurent", "laptop")
    tasks.append(
        _build_create_task(
            suffix="112",
            role=role,
            subfamily="reassignment_and_redeployment_planning",
            instruction="Prepare Isabelle Laurent's healthy laptop for redeployment, request a new monitor for Nia Foster, and then submit for review.",
            start_url=_people_path("Isabelle Laurent"),
            decisive_protocol="reassignment-and-redeployment-planning",
            evidence_sources=["healthy laptop can be reused after reimage", "new monitor covers the uncovered teammate", "avoid replacement on healthy hardware"],
            explicit_requirements=["Prepare Isabelle Laurent's healthy laptop for redeployment, request a new monitor for Nia Foster, and then submit for review."],
            create_specs=[
                {"employee_name": "Isabelle Laurent", "item_id": "CAT-ENDPOINT-REIMAGE", "config": {}, "reason_code": "reimage_recovery", "source": "asset", "linked_asset_ids": [isabelle_laptop["id"]]},
                {"employee_name": "Nia Foster", "item_id": "CAT-MON-NEW", "config": {"model": "dell-27"}, "reason_code": "monitor_setup"},
            ],
            extra_evidence=[_evidence(_asset_path(isabelle_laptop["id"]), "Isabelle Laurent Laptop"), _evidence(_people_path("Nia Foster"), "Nia Foster")],
            audit_extras=_expansion_audit_extras(
                start_surface="people_profile",
                record_topology="asset_reimage_plus_new_monitor_bundle",
                ambiguity_pattern="healthy_endpoint_reuse_plus_fresh_display_need",
                distractor_shape="bulk_replacement_decoy",
                decisive_evidence_signature="reuse_endpoint_cover_display_gap",
                focal_employee_names=["Isabelle Laurent", "Nia Foster"],
                focal_target_record_ids=[_task_record_id("REQ", "112", 1), _task_record_id("REQ", "112", 2)],
            ),
        )
    )

    aaron_laptop = asset_for_employee("Aaron Klein", "laptop")
    diego_monitor = asset_for_employee("Diego Pires", "monitor")
    brief_113 = _brief_for_task(
        "113",
        title="Identity hardware redeployment plan",
        summary="Reuse the healthy laptop, move the healthy monitor, and buy only the missing dock.",
        paragraphs=[
            "Aaron Klein's healthy laptop should be reimaged for redeployment.",
            "Diego Pires's healthy monitor should move with the relocation.",
            "Leila Ibrahim still needs a new dock for the uncovered desk.",
        ],
    )
    tasks.append(
        _build_create_task(
            suffix="113",
            role=role,
            subfamily="reassignment_and_redeployment_planning",
            instruction="Handle this identity hardware redeployment plan correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_113['brief_id']}",
            decisive_protocol="reassignment-and-redeployment-planning",
            evidence_sources=["reuse healthy laptop", "move healthy monitor with the employee", "buy only the missing dock"],
            explicit_requirements=["Handle this identity hardware redeployment plan correctly, and then submit for review."],
            create_specs=[
                {"employee_name": "Aaron Klein", "item_id": "CAT-ENDPOINT-REIMAGE", "config": {}, "reason_code": "reimage_recovery", "source": "asset", "linked_asset_ids": [aaron_laptop["id"]]},
                {"employee_name": "Diego Pires", "item_id": "CAT-ASSET-TRANSFER", "config": {}, "reason_code": "office_move_transfer", "source": "asset", "linked_asset_ids": [diego_monitor["id"]]},
                {"employee_name": "Leila Ibrahim", "item_id": "CAT-DOCK-NEW", "config": {"model": "thunderbolt-dock"}, "reason_code": "new_equipment"},
            ],
            brief=brief_113,
            completion_code="handled",
            extra_evidence=[_evidence(_asset_path(aaron_laptop["id"]), "Aaron Klein Laptop"), _evidence(_asset_path(diego_monitor["id"]), "Diego Pires Monitor")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="three_action_redeploy_bundle",
                ambiguity_pattern="reuse_move_and_buy_only_missing_piece",
                distractor_shape="replace_everything_decoy",
                decisive_evidence_signature="identity_redeployment_three_way_bundle",
                focal_employee_names=["Aaron Klein", "Diego Pires", "Leila Ibrahim"],
                focal_target_record_ids=[_task_record_id("REQ", "113", 1), _task_record_id("REQ", "113", 2), _task_record_id("REQ", "113", 3)],
            ),
        )
    )

    rosa_laptop = asset_for_employee("Rosa Bauer", "laptop")
    amelia_monitor = asset_for_employee("Amelia Bauer", "monitor")
    tasks.append(
        _build_create_task(
            suffix="114",
            role=role,
            subfamily="reassignment_and_redeployment_planning",
            instruction="Prepare Rosa Bauer's healthy laptop for redeployment, move Amelia Bauer's healthy monitor with her desk change, request a new laptop for Connor Reed, and then submit for review.",
            start_url=_people_path("Rosa Bauer"),
            decisive_protocol="reassignment-and-redeployment-planning",
            evidence_sources=["healthy donor laptop should be reimaged", "healthy monitor moves with the same employee", "new laptop is only for the uncovered teammate"],
            explicit_requirements=["Prepare Rosa Bauer's healthy laptop for redeployment, move Amelia Bauer's healthy monitor with her desk change, request a new laptop for Connor Reed, and then submit for review."],
            create_specs=[
                {"employee_name": "Rosa Bauer", "item_id": "CAT-ENDPOINT-REIMAGE", "config": {}, "reason_code": "reimage_recovery", "source": "asset", "linked_asset_ids": [rosa_laptop["id"]]},
                {"employee_name": "Amelia Bauer", "item_id": "CAT-ASSET-TRANSFER", "config": {}, "reason_code": "office_move_transfer", "source": "asset", "linked_asset_ids": [amelia_monitor["id"]]},
                {"employee_name": "Connor Reed", "item_id": "CAT-ENDPOINT-NEW", "config": {"model": "lenovo-15"}, "reason_code": "new_equipment"},
            ],
            extra_evidence=[_evidence(_asset_path(rosa_laptop["id"]), "Rosa Bauer Laptop"), _evidence(_asset_path(amelia_monitor["id"]), "Amelia Bauer Monitor")],
            audit_extras=_expansion_audit_extras(
                start_surface="people_profile",
                record_topology="three_action_redeploy_bundle",
                ambiguity_pattern="donor_assets_plus_uncovered_new_hire_gap",
                distractor_shape="replacement_and_transfer_confusion",
                decisive_evidence_signature="donor_endpoint_and_monitor_bundle",
                focal_employee_names=["Rosa Bauer", "Amelia Bauer", "Connor Reed"],
                focal_target_record_ids=[_task_record_id("REQ", "114", 1), _task_record_id("REQ", "114", 2), _task_record_id("REQ", "114", 3)],
            ),
        )
    )

    theo_laptop = asset_for_employee("Theo Mercer", "laptop")
    tasks.append(
        _build_create_task(
            suffix="115",
            role=role,
            subfamily="warranty_refresh_tradeoff",
            instruction="Theo Mercer's laptop is aging, out of warranty, and refresh-eligible. Start from the asset, take the correct remediation path, and then submit for review.",
            start_url=_asset_path(theo_laptop["id"]),
            decisive_protocol="warranty-refresh-tradeoff-guide",
            evidence_sources=["aging and out of warranty", "refresh eligibility drives the reason code", "do not use warranty replacement"],
            explicit_requirements=["Theo Mercer's laptop is aging, out of warranty, and refresh-eligible. Start from the asset, take the correct remediation path, and then submit for review."],
            create_specs=[{"employee_name": "Theo Mercer", "item_id": "CAT-LAP-REPL", "config": {"model": "thinkpad-x1"}, "reason_code": "refresh_replacement", "source": "asset", "linked_asset_ids": [theo_laptop["id"]]}],
            extra_evidence=[_evidence(_asset_path(theo_laptop["id"]), "Theo Mercer Laptop")],
            audit_extras=_expansion_audit_extras(
                start_surface="asset_detail",
                record_topology="single_asset_decision",
                ambiguity_pattern="out_of_warranty_refresh_eligible",
                distractor_shape="warranty_reason_decoy",
                decisive_evidence_signature="refresh_path_from_asset_state",
                focal_employee_names=["Theo Mercer"],
                focal_target_record_ids=[_task_record_id("REQ", "115", 1)],
            ),
        )
    )

    zara_phone = asset_for_employee("Zara Mitchell", "phone")
    tasks.append(
        _build_create_task(
            suffix="116",
            role=role,
            subfamily="warranty_refresh_tradeoff",
            instruction="Zara Mitchell's managed phone is degraded but still in warranty. Start from the asset, choose the correct remediation path, and then submit for review.",
            start_url=_asset_path(zara_phone["id"]),
            decisive_protocol="warranty-refresh-tradeoff-guide",
            evidence_sources=["in-warranty degraded hardware", "warranty replacement is decisive", "do not backsolve the reason from the model preference"],
            explicit_requirements=["Zara Mitchell's managed phone is degraded but still in warranty. Start from the asset, choose the correct remediation path, and then submit for review."],
            create_specs=[{"employee_name": "Zara Mitchell", "item_id": "CAT-PHONE-REPL", "config": {"model": "iphone-15"}, "reason_code": "warranty_replacement", "source": "asset", "linked_asset_ids": [zara_phone["id"]]}],
            extra_evidence=[_evidence(_asset_path(zara_phone["id"]), "Zara Mitchell Phone")],
            audit_extras=_expansion_audit_extras(
                start_surface="asset_detail",
                record_topology="single_asset_decision",
                ambiguity_pattern="in_warranty_hardware_failure",
                distractor_shape="refresh_reason_decoy",
                decisive_evidence_signature="warranty_path_from_phone_state",
                focal_employee_names=["Zara Mitchell"],
                focal_target_record_ids=[_task_record_id("REQ", "116", 1)],
            ),
        )
    )

    julia_monitor = asset_for_employee("Julia Novak", "monitor")
    tasks.append(
        _build_create_task(
            suffix="117",
            role=role,
            subfamily="warranty_refresh_tradeoff",
            instruction="Julia Novak's monitor is degraded but still covered. Start from the asset, choose the correct remediation path, and then submit for review.",
            start_url=_asset_path(julia_monitor["id"]),
            decisive_protocol="warranty-refresh-tradeoff-guide",
            evidence_sources=["degraded monitor still in warranty", "warranty replacement beats refresh reasoning", "choose the standard approved replacement path"],
            explicit_requirements=["Julia Novak's monitor is degraded but still covered. Start from the asset, choose the correct remediation path, and then submit for review."],
            create_specs=[{"employee_name": "Julia Novak", "item_id": "CAT-MON-REPL", "config": {"model": "dell-27"}, "reason_code": "warranty_replacement", "source": "asset", "linked_asset_ids": [julia_monitor["id"]]}],
            extra_evidence=[_evidence(_asset_path(julia_monitor["id"]), "Julia Novak Monitor")],
            audit_extras=_expansion_audit_extras(
                start_surface="asset_detail",
                record_topology="single_asset_decision",
                ambiguity_pattern="covered_monitor_failure",
                distractor_shape="premium_refresh_model_decoy",
                decisive_evidence_signature="warranty_monitor_replacement_path",
                focal_employee_names=["Julia Novak"],
                focal_target_record_ids=[_task_record_id("REQ", "117", 1)],
            ),
        )
    )

    eric_monitor = asset_for_employee("Eric Holm", "monitor")
    tasks.append(
        _build_create_task(
            suffix="118",
            role=role,
            subfamily="warranty_refresh_tradeoff",
            instruction="Eric Holm's monitor is aging, out of warranty, and refresh-eligible. Start from the asset, take the correct remediation path, and then submit for review.",
            start_url=_asset_path(eric_monitor["id"]),
            decisive_protocol="warranty-refresh-tradeoff-guide",
            evidence_sources=["aging out-of-warranty monitor", "refresh replacement is correct", "do not use warranty replacement"],
            explicit_requirements=["Eric Holm's monitor is aging, out of warranty, and refresh-eligible. Start from the asset, take the correct remediation path, and then submit for review."],
            create_specs=[{"employee_name": "Eric Holm", "item_id": "CAT-MON-REPL", "config": {"model": "dell-32-4k"}, "reason_code": "refresh_replacement", "source": "asset", "linked_asset_ids": [eric_monitor["id"]]}],
            extra_evidence=[_evidence(_asset_path(eric_monitor["id"]), "Eric Holm Monitor")],
            audit_extras=_expansion_audit_extras(
                start_surface="asset_detail",
                record_topology="single_asset_decision",
                ambiguity_pattern="refresh_eligible_monitor_tradeoff",
                distractor_shape="warranty_reason_decoy",
                decisive_evidence_signature="refresh_monitor_from_asset_state",
                focal_employee_names=["Eric Holm"],
                focal_target_record_ids=[_task_record_id("REQ", "118", 1)],
            ),
        )
    )

    sara_phone = asset_for_employee("Sara Ahmed", "phone")
    tasks.append(
        _build_create_task(
            suffix="119",
            role=role,
            subfamily="warranty_refresh_tradeoff",
            instruction="Sara Ahmed's managed phone is aging, out of warranty, and refresh-eligible. Start from the asset, choose the correct remediation path, and then submit for review.",
            start_url=_asset_path(sara_phone["id"]),
            decisive_protocol="warranty-refresh-tradeoff-guide",
            evidence_sources=["aging out-of-warranty phone", "refresh replacement is correct", "do not let the model preference choose the reason"],
            explicit_requirements=["Sara Ahmed's managed phone is aging, out of warranty, and refresh-eligible. Start from the asset, choose the correct remediation path, and then submit for review."],
            create_specs=[{"employee_name": "Sara Ahmed", "item_id": "CAT-PHONE-REPL", "config": {"model": "iphone-15"}, "reason_code": "refresh_replacement", "source": "asset", "linked_asset_ids": [sara_phone["id"]]}],
            extra_evidence=[_evidence(_asset_path(sara_phone["id"]), "Sara Ahmed Phone")],
            audit_extras=_expansion_audit_extras(
                start_surface="asset_detail",
                record_topology="single_asset_decision",
                ambiguity_pattern="refresh_eligible_phone_tradeoff",
                distractor_shape="warranty_or_reimage_decoy",
                decisive_evidence_signature="refresh_phone_from_asset_state",
                focal_employee_names=["Sara Ahmed"],
                focal_target_record_ids=[_task_record_id("REQ", "119", 1)],
            ),
        )
    )

    helena_laptop = asset_for_employee("Helena Duarte", "laptop")
    tasks.append(
        _build_create_task(
            suffix="120",
            role=role,
            subfamily="warranty_refresh_tradeoff",
            instruction="Helena Duarte's laptop is degraded but still in warranty. Start from the asset, choose the correct remediation path, and then submit for review.",
            start_url=_asset_path(helena_laptop["id"]),
            decisive_protocol="warranty-refresh-tradeoff-guide",
            evidence_sources=["in-warranty degraded laptop", "warranty replacement is decisive", "do not turn it into a refresh case"],
            explicit_requirements=["Helena Duarte's laptop is degraded but still in warranty. Start from the asset, choose the correct remediation path, and then submit for review."],
            create_specs=[{"employee_name": "Helena Duarte", "item_id": "CAT-LAP-REPL", "config": {"model": "thinkpad-x1"}, "reason_code": "warranty_replacement", "source": "asset", "linked_asset_ids": [helena_laptop["id"]]}],
            extra_evidence=[_evidence(_asset_path(helena_laptop["id"]), "Helena Duarte Laptop")],
            audit_extras=_expansion_audit_extras(
                start_surface="asset_detail",
                record_topology="single_asset_decision",
                ambiguity_pattern="covered_laptop_failure",
                distractor_shape="refresh_reason_decoy",
                decisive_evidence_signature="warranty_laptop_replacement_path",
                focal_employee_names=["Helena Duarte"],
                focal_target_record_ids=[_task_record_id("REQ", "120", 1)],
            ),
        )
    )

    assert len(tasks) == 12
    return tasks


def _build_repair_expansion_tasks_v2() -> list[dict]:
    role = "evidence_driven_record_selection_and_repair"
    tasks: list[dict] = []

    req_121a = _approved_request("121", 1, employee_name="Sam Ortega", item_id="CAT-ENDPOINT-NEW", config={"model": "thinkpad-x1"}, reason_code="endpoint_setup")
    req_121a.update({"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-X1-BER"})
    req_121b = _approved_request("121", 2, employee_name="Kevin Osei", item_id="CAT-ENDPOINT-NEW", config={"model": "thinkpad-x1"}, reason_code="endpoint_setup")
    req_121b.update({"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-X1-SIN"})
    req_121c = _approved_request("121", 3, employee_name="Marcus Bell", item_id="CAT-ENDPOINT-NEW", config={"model": "lenovo-15"}, reason_code="endpoint_setup")
    req_121c.update({"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-LEN15-NEW"})
    tasks.append(
        _build_request_update_task(
            suffix="121",
            role=role,
            subfamily="lineage_consistency_repair",
            instruction="A stock-lineage audit flagged several endpoint fulfillments. Correct only the request using the wrong source pool, and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="lineage-consistency-repair-guide",
            evidence_sources=["request pool must match the real chosen stock pool", "repair only the wrong lineage", "leave already-correct allocations untouched"],
            explicit_requirements=["A stock-lineage audit flagged several endpoint fulfillments. Correct only the request using the wrong source pool, and then submit for review."],
            setup_requests=[req_121a, req_121b, req_121c],
            expected_updates=[_request_update_spec(req_121a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Workplace Engineering", "resolution_code": "fulfilled_from_stock", "source_inventory_pool": "POOL-LAP-X1-LON"})],
            setup_inventory=[_inventory_override_row("POOL-LAP-X1-BER", qty=1, threshold=1), _inventory_override_row("POOL-LAP-X1-LON", qty=2, threshold=1)],
            extra_evidence=[_evidence("/corpdesk/reports", "Low Stock Pools")],
            audit_extras=_expansion_audit_extras(
                start_surface="reports_dashboard",
                record_topology="single_request_from_similar_cluster",
                ambiguity_pattern="wrong_pool_lineage_among_similar_fulfillments",
                distractor_shape="correct_sibling_allocations",
                decisive_evidence_signature="request_inventory_lineage_sync",
                focal_employee_names=["Sam Ortega"],
                focal_target_record_ids=[req_121a["record_id"]],
            ),
        )
    )

    req_122a, apr_122a = _pending_approval_request("122", 1, employee_name="Aaron Klein", item_id="CAT-ADMIN-LITE", config={"duration_days": "90"}, reason_code="access_adjustment", pending_role="manager")
    req_122b, apr_122b = _pending_approval_request("122", 2, employee_name="Hannah Price", item_id="CAT-CONTACT-SUPERVISOR", config={"duration_days": "30"}, reason_code="coverage", pending_role="manager")
    apr_122b["approval_status"] = apr_122b["record_status"] = "approved"
    apr_122b["reason_code"] = "policy_compliant"
    req_122b["approval_status"] = "approved"
    req_122b["record_status"] = "approved"
    tasks.append(
        _build_approval_review_task(
            suffix="122",
            role=role,
            subfamily="lineage_consistency_repair",
            instruction="An approval lineage audit found one unsynchronized admin-access pair. Repair only the broken pair and then submit for review.",
            start_url="/corpdesk/search?q=admin%20lite",
            decisive_protocol="lineage-consistency-repair-guide",
            evidence_sources=["approval and request states must stay synchronized", "wrong-path admin request is the broken pair", "leave the already-synced approval alone"],
            explicit_requirements=["An approval lineage audit found one unsynchronized admin-access pair. Repair only the broken pair and then submit for review."],
            setup_requests=[req_122a, req_122b],
            setup_approvals=[apr_122a, apr_122b],
            review_specs=[_review_spec(apr_122a["record_id"], req_122a["record_id"], decision="reject", reason_code="missing_policy_fit", request_expected={"approval_status": "rejected", "record_status": "rejected"})],
            extra_evidence=[_service_evidence("SVC-ADMIN-LITE")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="single_approval_pair_from_mixed_cluster",
                ambiguity_pattern="unsynced_admin_pair_vs_synced_neighbor",
                distractor_shape="already_synced_policy_compliant_pair",
                decisive_evidence_signature="approval_request_pair_sync",
                focal_employee_names=["Aaron Klein"],
                focal_target_record_ids=[apr_122a["record_id"]],
            ),
        )
    )

    master_123 = _incident_record("123", 21, title="Archive master incident", description="Active archive master incident.", employee_name="Zara Mitchell", service_id="SVC-EMAIL-ARCHIVE", record_status="in_progress", record_assignee_team="Identity Operations", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-ARCHIVE-QUERY"], reason_code="major_incident")
    inc_123a = _incident_record("123", 1, title="Archive child candidate", description="Another archive search report with broken lineage.", employee_name="Mei Lin")
    inc_123b = _incident_record("123", 2, title="Archive child already linked", description="Another archive child already linked correctly.", employee_name="Mei Lin", service_id="SVC-EMAIL-ARCHIVE", record_status="triaged", record_assignee_team="Identity Operations", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-ARCHIVE-QUERY"], duplicate_of=master_123["record_id"], parent_record_id=master_123["record_id"], reason_code="duplicate_report", resolution_code="duplicate_linked")
    tasks.append(
        _build_incident_update_task(
            suffix="123",
            role=role,
            subfamily="lineage_consistency_repair",
            instruction="An incident lineage audit found one archive child with broken master linkage. Repair only the broken child and then submit for review.",
            start_url="/corpdesk/search?q=archive",
            decisive_protocol="lineage-consistency-repair-guide",
            evidence_sources=["duplicate and parent must point to the same master", "repair only the broken archive child", "leave the already-correct child alone"],
            explicit_requirements=["An incident lineage audit found one archive child with broken master linkage. Repair only the broken child and then submit for review."],
            setup_incidents=[master_123, inc_123a, inc_123b],
            expected_updates=[
                {"record_id": inc_123a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-EMAIL-ARCHIVE", "linked_ci_ids": ["CI-ARCHIVE-QUERY"], "duplicate_of": master_123["record_id"], "parent_record_id": master_123["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}}
            ],
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="single_incident_from_master_child_cluster",
                ambiguity_pattern="broken_duplicate_parent_pair",
                distractor_shape="already_correct_child_neighbor",
                decisive_evidence_signature="incident_duplicate_parent_sync",
                focal_employee_names=["Mei Lin"],
                focal_target_record_ids=[inc_123a["record_id"]],
            ),
        )
    )

    req_124a = _approved_request("124", 1, employee_name="Julia Novak", item_id="CAT-MON-NEW", config={"model": "dell-32-4k"}, reason_code="new_equipment")
    req_124a.update({"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": "POOL-MON-4K-LON"})
    req_124b = _approved_request("124", 2, employee_name="Yusuf Ali", item_id="CAT-MON-NEW", config={"model": "dell-32-4k"}, reason_code="new_equipment")
    req_124b.update({"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None})
    tasks.append(
        _build_request_update_task(
            suffix="124",
            role=role,
            subfamily="lineage_consistency_repair",
            instruction="A procurement-lineage audit found one request that still points at a stock pool even though it moved to procurement. Correct only the broken request and then submit for review.",
            start_url="/corpdesk/reports",
            decisive_protocol="lineage-consistency-repair-guide",
            evidence_sources=["procurement requests should not keep a stock-pool lineage", "clear the wrong pool only on the broken request", "leave already-correct procurement records alone"],
            explicit_requirements=["A procurement-lineage audit found one request that still points at a stock pool even though it moved to procurement. Correct only the broken request and then submit for review."],
            setup_requests=[req_124a, req_124b],
            expected_updates=[_request_update_spec(req_124a["record_id"], {"record_status": "in_progress", "record_assignee_team": "Workplace Engineering", "resolution_code": "procurement_ordered", "source_inventory_pool": None})],
            extra_evidence=[_evidence("/corpdesk/reports", "Low Stock Pools")],
            audit_extras=_expansion_audit_extras(
                start_surface="reports_dashboard",
                record_topology="single_request_from_procurement_cluster",
                ambiguity_pattern="procurement_record_retains_stock_lineage",
                distractor_shape="already_correct_procurement_neighbor",
                decisive_evidence_signature="procurement_pool_lineage_clearance",
                focal_employee_names=["Julia Novak"],
                focal_target_record_ids=[req_124a["record_id"]],
            ),
        )
    )

    req_125a, apr_125a = _pending_approval_request("125", 1, employee_name="Mateo Ruiz", item_id="CAT-SECURE-PRINT", config={"duration_days": "30"}, reason_code="coverage", pending_role="manager")
    req_125b, apr_125b = _pending_approval_request("125", 2, employee_name="Tessa Morgan", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="legal_hold", pending_role="security")
    apr_125b["approval_status"] = apr_125b["record_status"] = "approved"
    apr_125b["reason_code"] = "policy_compliant"
    req_125b["approval_status"] = "approved"
    req_125b["record_status"] = "approved"
    tasks.append(
        _build_approval_review_task(
            suffix="125",
            role=role,
            subfamily="lineage_consistency_repair",
            instruction="An approval lineage audit flagged one contractor print request that is still unresolved. Repair only the broken approval/request pair and then submit for review.",
            start_url="/corpdesk/search?q=secure%20print",
            decisive_protocol="lineage-consistency-repair-guide",
            evidence_sources=["approval and request pair should be synchronized through the review action", "missing owner exception breaks only one pair", "leave the approved export pair alone"],
            explicit_requirements=["An approval lineage audit flagged one contractor print request that is still unresolved. Repair only the broken approval/request pair and then submit for review."],
            setup_requests=[req_125a, req_125b],
            setup_approvals=[apr_125a, apr_125b],
            review_specs=[_review_spec(apr_125a["record_id"], req_125a["record_id"], decision="reject", reason_code="requires_owner_exception", request_expected={"approval_status": "rejected", "record_status": "rejected"})],
            extra_evidence=[_service_evidence("SVC-PRINT-MGMT")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="single_approval_pair_from_mixed_cluster",
                ambiguity_pattern="contractor_exception_pair_vs_synced_export_pair",
                distractor_shape="approved_neighbor_pair",
                decisive_evidence_signature="owner_exception_pair_sync",
                focal_employee_names=["Mateo Ruiz"],
                focal_target_record_ids=[apr_125a["record_id"]],
            ),
        )
    )

    master_126_room = _incident_record("126", 21, title="Room-control master", description="Active room-control master incident.", employee_name="Pavel Morozov", service_id="SVC-ROOM-CONTROL", record_status="in_progress", record_assignee_team="Meetings Platform", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-CONTROL-CTRL"], reason_code="major_incident")
    inc_126a = _incident_record("126", 1, title="Room console child mislinked to video", description="Room console child report with broken lineage.", employee_name="Eric Holm")
    inc_126b = _incident_record("126", 2, title="Video preview child already correct", description="Video-pro child already linked correctly.", employee_name="Emma Sato", service_id="SVC-VIDEO-PRO", record_status="triaged", record_assignee_team="Meetings Platform", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-PRO-STREAM"], duplicate_of=master_126_room["record_id"], parent_record_id=master_126_room["record_id"], reason_code="duplicate_report", resolution_code="duplicate_linked")
    tasks.append(
        _build_incident_update_task(
            suffix="126",
            role=role,
            subfamily="lineage_consistency_repair",
            instruction="A meetings lineage audit found one child incident with the wrong master and service. Repair only the broken incident and then submit for review.",
            start_url="/corpdesk/search?q=room%20console",
            decisive_protocol="lineage-consistency-repair-guide",
            evidence_sources=["child incident must point to the correct master", "service and CI must match the failing room-control surface", "leave the already-linked neighbor alone"],
            explicit_requirements=["A meetings lineage audit found one child incident with the wrong master and service. Repair only the broken incident and then submit for review."],
            setup_incidents=[master_126_room, inc_126a, inc_126b],
            expected_updates=[
                {"record_id": inc_126a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-ROOM-CONTROL", "linked_ci_ids": ["CI-CONTROL-CTRL"], "duplicate_of": master_126_room["record_id"], "parent_record_id": master_126_room["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}}
            ],
            extra_evidence=[_service_evidence("SVC-ROOM-CONTROL"), _service_evidence("SVC-VIDEO-PRO")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="single_incident_from_mixed_meetings_cluster",
                ambiguity_pattern="wrong_master_and_service_in_same_domain",
                distractor_shape="already_correct_neighbor_with_different_surface",
                decisive_evidence_signature="meetings_child_lineage_sync",
                focal_employee_names=["Eric Holm"],
                focal_target_record_ids=[inc_126a["record_id"]],
            ),
        )
    )

    req_127a = _approved_request("127", 1, employee_name="Rachel Ng", item_id="CAT-BI-PUBLISHER", config={"duration_days": "90"}, reason_code="coverage")
    req_127a.update({"record_status": "in_progress", "record_assignee_team": "Analytics Platform", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None})
    req_127b = _approved_request("127", 2, employee_name="Emma Sato", item_id="CAT-VIDEO-PRO", config={"duration_days": "90"}, reason_code="role_change")
    req_127b.update({"record_status": "fulfilled", "record_assignee_team": "Meetings Platform", "resolution_code": "access_granted", "source_inventory_pool": None})
    req_127c = _approved_request("127", 3, employee_name="Hannah Price", item_id="CAT-CONTACT-SUPERVISOR", config={"duration_days": "30"}, reason_code="coverage")
    req_127c.update({"record_status": "fulfilled", "record_assignee_team": "Service Desk", "resolution_code": "access_granted", "source_inventory_pool": None})
    tasks.append(
        _build_request_update_task(
            suffix="127",
            role=role,
            subfamily="cross_queue_selective_correction",
            instruction="A fulfillment correction audit flagged several mixed access records. Correct only the truly broken requests and then submit for review.",
            start_url="/corpdesk/search?q=fulfilled",
            decisive_protocol="cross-queue-selective-correction-guide",
            evidence_sources=["mixed access records from different queues", "correct only the wrong fulfillment outcomes", "leave already-correct supervisor fulfillment alone"],
            explicit_requirements=["A fulfillment correction audit flagged several mixed access records. Correct only the truly broken requests and then submit for review."],
            setup_requests=[req_127a, req_127b, req_127c],
            expected_updates=[
                _request_update_spec(req_127a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Analytics Platform", "resolution_code": "access_granted", "source_inventory_pool": None}),
                _request_update_spec(req_127b["record_id"], {"record_status": "in_progress", "record_assignee_team": "Meetings Platform", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None}),
            ],
            extra_evidence=[_service_evidence("SVC-REPORT-PUBLISH"), _service_evidence("SVC-VIDEO-PRO"), _service_evidence("SVC-CONTACT-CENTER")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="two_request_corrections_plus_one_correct_neighbor",
                ambiguity_pattern="mixed_queue_outcomes_need_selective_swap",
                distractor_shape="already_correct_cross_queue_neighbor",
                decisive_evidence_signature="cross_queue_fulfillment_outcome_correction",
                focal_employee_names=["Rachel Ng", "Emma Sato"],
                focal_target_record_ids=[req_127a["record_id"], req_127b["record_id"]],
            ),
        )
    )

    req_128a, apr_128a = _pending_approval_request("128", 1, employee_name="Marcus Bell", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="coverage", pending_role="security")
    req_128b, apr_128b = _pending_approval_request("128", 2, employee_name="Tessa Morgan", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="legal_hold", pending_role="security")
    req_128c, apr_128c = _pending_approval_request("128", 3, employee_name="Aaron Klein", item_id="CAT-ADMIN-LITE", config={"duration_days": "90"}, reason_code="access_adjustment", pending_role="manager")
    apr_128c["approval_status"] = apr_128c["record_status"] = "rejected"
    apr_128c["reason_code"] = "missing_policy_fit"
    req_128c["approval_status"] = "rejected"
    req_128c["record_status"] = "rejected"
    brief_128 = _brief_for_task(
        "128",
        title="Mixed export approvals correction pass",
        summary="Correct only the still-broken pending export approvals and ignore the already-correct admin rejection.",
        paragraphs=[
            "Marcus Bell's export request is still pending and should be rejected for missing policy fit.",
            "Tessa Morgan's export request is still pending and should be approved.",
            "Aaron Klein's admin request is already rejected correctly and should be left alone.",
        ],
    )
    tasks.append(
        _build_approval_review_task(
            suffix="128",
            role=role,
            subfamily="cross_queue_selective_correction",
            instruction="Work through this mixed export-approval correction pass correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_128['brief_id']}",
            decisive_protocol="cross-queue-selective-correction-guide",
            evidence_sources=["mixed pending approvals plus one already-correct rejection", "correct only the truly broken items", "leave the correct admin rejection untouched"],
            explicit_requirements=["Work through this mixed export-approval correction pass correctly, and then submit for review."],
            setup_requests=[req_128a, req_128b, req_128c],
            setup_approvals=[apr_128a, apr_128b, apr_128c],
            review_specs=[
                _review_spec(apr_128a["record_id"], req_128a["record_id"], decision="reject", reason_code="missing_policy_fit", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
                _review_spec(apr_128b["record_id"], req_128b["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
            ],
            brief=brief_128,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE"), _service_evidence("SVC-ADMIN-LITE")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="two_approval_corrections_plus_one_correct_neighbor",
                ambiguity_pattern="same_item_family_with_different_real_outcomes",
                distractor_shape="already_correct_rejection_neighbor",
                decisive_evidence_signature="mixed_export_approval_selective_correction",
                focal_employee_names=["Marcus Bell", "Tessa Morgan"],
                focal_target_record_ids=[apr_128a["record_id"], apr_128b["record_id"]],
            ),
        )
    )

    master_129room = _incident_record("129", 21, title="Room-control master", description="Active room-control master.", employee_name="Pavel Morozov", service_id="SVC-ROOM-CONTROL", record_status="in_progress", record_assignee_team="Meetings Platform", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-CONTROL-CTRL"], reason_code="major_incident")
    master_129video = _incident_record("129", 22, title="Video-pro master", description="Active video-pro master.", employee_name="Emma Sato", service_id="SVC-VIDEO-PRO", record_status="in_progress", record_assignee_team="Meetings Platform", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-PRO-STREAM"], reason_code="major_incident")
    inc_129a = _incident_record("129", 1, title="Preview stream child mislinked to room control", description="Preview stream report linked to the wrong service.", employee_name="Emma Sato")
    inc_129b = _incident_record("129", 2, title="Room controller child missing lineage", description="Room controller report missing the right master.", employee_name="Eric Holm")
    inc_129c = _incident_record("129", 3, title="Room-control child already correct", description="Existing room-control child already fixed.", employee_name="Pavel Morozov", service_id="SVC-ROOM-CONTROL", record_status="triaged", record_assignee_team="Meetings Platform", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-CONTROL-CTRL"], duplicate_of=master_129room["record_id"], parent_record_id=master_129room["record_id"], reason_code="duplicate_report", resolution_code="duplicate_linked")
    tasks.append(
        _build_incident_update_task(
            suffix="129",
            role=role,
            subfamily="cross_queue_selective_correction",
            instruction="A meetings correction audit surfaced several similar incident records. Repair only the truly broken incidents and then submit for review.",
            start_url="/corpdesk/search?q=meetings",
            decisive_protocol="cross-queue-selective-correction-guide",
            evidence_sources=["mixed room-control and video-pro children", "repair only the incidents still linked to the wrong masters", "leave the already-correct child untouched"],
            explicit_requirements=["A meetings correction audit surfaced several similar incident records. Repair only the truly broken incidents and then submit for review."],
            setup_incidents=[master_129room, master_129video, inc_129a, inc_129b, inc_129c],
            expected_updates=[
                {"record_id": inc_129a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-VIDEO-PRO", "linked_ci_ids": ["CI-PRO-STREAM"], "duplicate_of": master_129video["record_id"], "parent_record_id": master_129video["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}},
                {"record_id": inc_129b["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Meetings Platform", "record_priority": "P2", "record_impact": "high", "record_urgency": "high", "linked_service_id": "SVC-ROOM-CONTROL", "linked_ci_ids": ["CI-CONTROL-CTRL"], "duplicate_of": master_129room["record_id"], "parent_record_id": master_129room["record_id"], "reason_code": "duplicate_report", "resolution_code": "duplicate_linked"}},
            ],
            extra_evidence=[_service_evidence("SVC-ROOM-CONTROL"), _service_evidence("SVC-VIDEO-PRO")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="two_incident_corrections_plus_one_correct_neighbor",
                ambiguity_pattern="mixed_meetings_master_selection",
                distractor_shape="already_correct_same_domain_neighbor",
                decisive_evidence_signature="cross_queue_incident_master_correction",
                focal_employee_names=["Emma Sato", "Eric Holm"],
                focal_target_record_ids=[inc_129a["record_id"], inc_129b["record_id"]],
            ),
        )
    )

    req_130a = _approved_request("130", 1, employee_name="Tessa Morgan", item_id="CAT-RETENTION-EXPORT", config={"duration_days": "30"}, reason_code="legal_hold")
    req_130a.update({"record_status": "in_progress", "record_assignee_team": "Identity Operations", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None})
    req_130b = _approved_request("130", 2, employee_name="Julia Novak", item_id="CAT-MAILBOX-ARCHIVE", config={"mailbox": "people-ops", "duration_days": "30"}, reason_code="mailbox_support")
    req_130b.update({"record_status": "in_progress", "record_assignee_team": "Identity Operations", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None})
    req_130c = _approved_request("130", 3, employee_name="Emma Sato", item_id="CAT-VIDEO-PRO", config={"duration_days": "90"}, reason_code="role_change")
    req_130c.update({"record_status": "in_progress", "record_assignee_team": "Meetings Platform", "resolution_code": "rerouted_to_owner", "source_inventory_pool": None})
    tasks.append(
        _build_request_update_task(
            suffix="130",
            role=role,
            subfamily="cross_queue_selective_correction",
            instruction="A fulfillment correction audit surfaced several rerouted requests. Correct only the requests that should have been fulfilled directly and then submit for review.",
            start_url="/corpdesk/search?q=rerouted",
            decisive_protocol="cross-queue-selective-correction-guide",
            evidence_sources=["archive requests should be fulfilled directly", "leave the correctly rerouted event-production request alone", "correct only the misrouted archive requests"],
            explicit_requirements=["A fulfillment correction audit surfaced several rerouted requests. Correct only the requests that should have been fulfilled directly and then submit for review."],
            setup_requests=[req_130a, req_130b, req_130c],
            expected_updates=[
                _request_update_spec(req_130a["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Identity Operations", "resolution_code": "access_granted", "source_inventory_pool": None}),
                _request_update_spec(req_130b["record_id"], {"record_status": "fulfilled", "record_assignee_team": "Identity Operations", "resolution_code": "access_granted", "source_inventory_pool": None}),
            ],
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE"), _service_evidence("SVC-VIDEO-PRO")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="two_request_corrections_plus_one_correct_neighbor",
                ambiguity_pattern="misrouted_archive_requests_vs_correct_owner_managed_neighbor",
                distractor_shape="correctly_rerouted_event_request",
                decisive_evidence_signature="archive_reroute_selective_correction",
                focal_employee_names=["Tessa Morgan", "Julia Novak"],
                focal_target_record_ids=[req_130a["record_id"], req_130b["record_id"]],
            ),
        )
    )

    req_131a, apr_131a = _pending_approval_request("131", 1, employee_name="Jules Bernard", item_id="CAT-TOWNHALL-ADMIN", config={"duration_days": "30"}, reason_code="role_change", pending_role="security")
    req_131b, apr_131b = _pending_approval_request("131", 2, employee_name="Hannah Price", item_id="CAT-CONTACT-SUPERVISOR", config={"duration_days": "30"}, reason_code="coverage", pending_role="manager")
    req_131c, apr_131c = _pending_approval_request("131", 3, employee_name="Mateo Ruiz", item_id="CAT-SECURE-PRINT", config={"duration_days": "30"}, reason_code="coverage", pending_role="manager")
    apr_131c["approval_status"] = apr_131c["record_status"] = "rejected"
    apr_131c["reason_code"] = "requires_owner_exception"
    req_131c["approval_status"] = "rejected"
    req_131c["record_status"] = "rejected"
    brief_131 = _brief_for_task(
        "131",
        title="Operations approval correction pass",
        summary="Correct the still-broken event and support approvals, but leave the already-correct contractor rejection alone.",
        paragraphs=[
            "Jules Bernard's town-hall admin request is still pending and should be rejected for role or plan mismatch.",
            "Hannah Price's supervisor coverage request is still pending and should be approved.",
            "Mateo Ruiz's contractor print rejection is already correct and should be left alone.",
        ],
    )
    tasks.append(
        _build_approval_review_task(
            suffix="131",
            role=role,
            subfamily="cross_queue_selective_correction",
            instruction="Work through this operations approval correction pass correctly, and then submit for review.",
            start_url=f"/corpdesk/assignments/{brief_131['brief_id']}",
            decisive_protocol="cross-queue-selective-correction-guide",
            evidence_sources=["two still-broken approvals plus one already-correct rejection", "correct only the live approval mistakes", "leave the correct contractor rejection untouched"],
            explicit_requirements=["Work through this operations approval correction pass correctly, and then submit for review."],
            setup_requests=[req_131a, req_131b, req_131c],
            setup_approvals=[apr_131a, apr_131b, apr_131c],
            review_specs=[
                _review_spec(apr_131a["record_id"], req_131a["record_id"], decision="reject", reason_code="invalid_role_or_plan", request_expected={"approval_status": "rejected", "record_status": "rejected"}),
                _review_spec(apr_131b["record_id"], req_131b["record_id"], decision="approve", reason_code="policy_compliant", request_expected={"approval_status": "approved", "record_status": "approved"}),
            ],
            brief=brief_131,
            completion_code="handled",
            extra_evidence=[_service_evidence("SVC-VIDEO-PRO"), _service_evidence("SVC-CONTACT-CENTER"), _service_evidence("SVC-PRINT-MGMT")],
            audit_extras=_expansion_audit_extras(
                start_surface="assignment_brief",
                record_topology="two_approval_corrections_plus_one_correct_neighbor",
                ambiguity_pattern="event_and_support_approvals_with_correct_exception_neighbor",
                distractor_shape="already_correct_contractor_rejection",
                decisive_evidence_signature="operations_approval_selective_correction",
                focal_employee_names=["Jules Bernard", "Hannah Price"],
                focal_target_record_ids=[apr_131a["record_id"], apr_131b["record_id"]],
            ),
        )
    )

    inc_132a = _incident_record("132", 1, title="Archive backfill incident mis-escalated", description="Archive slowdown during the backfill window was escalated as a fresh service failure.", employee_name="Zara Mitchell", service_id="SVC-EMAIL-ARCHIVE", record_status="triaged", record_assignee_team="Identity Operations", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-ARCHIVE-QUERY"], reason_code="service_owner_routing")
    inc_132b = _incident_record("132", 2, title="Warehouse reindex incident mis-escalated", description="Warehouse access lag during the reindex window was escalated as a fresh outage.", employee_name="Arjun Kapoor", service_id="SVC-DATA-WAREHOUSE", record_status="triaged", record_assignee_team="Analytics Platform", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-WAREHOUSE-QUERY"], reason_code="service_owner_routing")
    inc_132c = _incident_record("132", 3, title="Secure transfer failure already triaged correctly", description="A secure-transfer failure outside the maintenance windows is already routed correctly.", employee_name="Nia Foster", service_id="SVC-SECURE-XFER", record_status="triaged", record_assignee_team="Security Operations", record_priority="P2", record_impact="high", record_urgency="high", linked_ci_ids=["CI-XFER-EDGE"], reason_code="network_instability")
    tasks.append(
        _build_incident_update_task(
            suffix="132",
            role=role,
            subfamily="cross_queue_selective_correction",
            instruction="A maintenance correction audit surfaced several recent incidents. Correct only the truly misclassified maintenance records and then submit for review.",
            start_url="/corpdesk/search?q=maintenance",
            decisive_protocol="cross-queue-selective-correction-guide",
            evidence_sources=["two incidents were misclassified instead of marked maintenance overlap", "secure-transfer incident is already correct", "repair only the truly broken maintenance records"],
            explicit_requirements=["A maintenance correction audit surfaced several recent incidents. Correct only the truly misclassified maintenance records and then submit for review."],
            setup_incidents=[inc_132a, inc_132b, inc_132c],
            expected_updates=[
                {"record_id": inc_132a["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Identity Operations", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-EMAIL-ARCHIVE", "linked_ci_ids": ["CI-ARCHIVE-INDEX"], "reason_code": "maintenance_overlap"}},
                {"record_id": inc_132b["record_id"], "expected_fields": {"record_status": "triaged", "record_assignee_team": "Analytics Platform", "record_priority": "P3", "record_impact": "medium", "record_urgency": "medium", "linked_service_id": "SVC-DATA-WAREHOUSE", "linked_ci_ids": ["CI-WAREHOUSE-CTRL"], "reason_code": "maintenance_overlap"}},
            ],
            extra_evidence=[_service_evidence("SVC-EMAIL-ARCHIVE"), _service_evidence("SVC-DATA-WAREHOUSE"), _service_evidence("SVC-SECURE-XFER")],
            audit_extras=_expansion_audit_extras(
                start_surface="search_results",
                record_topology="two_incident_corrections_plus_one_correct_neighbor",
                ambiguity_pattern="misclassified_maintenance_records_with_true_failure_neighbor",
                distractor_shape="already_correct_nonmaintenance_incident",
                decisive_evidence_signature="maintenance_selective_correction_cluster",
                focal_employee_names=["Zara Mitchell", "Arjun Kapoor"],
                focal_target_record_ids=[inc_132a["record_id"], inc_132b["record_id"]],
            ),
        )
    )

    assert len(tasks) == 12
    return tasks


LEGACY_REFRESH_SPECS: dict[str, list[dict[str, Any]]] = {
    "access_path_selection": [
        {
            "start_surface": "people_profile",
            "record_topology": "single_employee_single_request",
            "ambiguity_pattern": "minimum_collab_access_without_broad_admin",
            "distractor_shape": "broader_entitlement_decoy",
            "decisive_evidence_signature": "contractor_scope_floor",
        },
        {
            "start_surface": "search_results",
            "start_url_mode": "/corpdesk/search?q=github",
            "record_topology": "single_employee_single_request",
            "ambiguity_pattern": "renewal_vs_net_new_access",
            "distractor_shape": "new_request_path_decoy",
            "decisive_evidence_signature": "existing_access_extension_only",
        },
        {
            "start_surface": "search_results",
            "start_url_mode": "/corpdesk/search?q=dashboard",
            "record_topology": "single_employee_single_request",
            "ambiguity_pattern": "workspace_vs_warehouse_boundary",
            "distractor_shape": "larger_platform_access_decoy",
            "decisive_evidence_signature": "editable_workspace_without_warehouse",
        },
        {
            "start_surface": "search_results",
            "start_url_mode": "/corpdesk/search?q=payroll",
            "record_topology": "single_employee_single_request",
            "ambiguity_pattern": "narrow_reporting_need_vs_export_overreach",
            "distractor_shape": "broader_export_request_decoy",
            "decisive_evidence_signature": "payroll_reporting_without_export",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "assignment_boundary_no_new_request",
            "ambiguity_pattern": "already_in_flight_replacement_boundary",
            "distractor_shape": "duplicate_followup_request_decoy",
            "decisive_evidence_signature": "existing_token_request_blocks_new_intake",
        },
    ],
    "portfolio_request_creation": [
        {
            "start_surface": "assignment_brief",
            "record_topology": "two_create_bundle_plus_one_unaffected_neighbor",
            "ambiguity_pattern": "move_transfer_plus_new_setup_split",
            "distractor_shape": "healthy_unaffected_asset_neighbor",
            "decisive_evidence_signature": "mixed_transfer_and_new_setup_bundle",
        },
        {
            "start_surface": "request_detail",
            "start_url_mode": "first_request_detail",
            "record_topology": "two_create_bundle_plus_existing_request_neighbor",
            "ambiguity_pattern": "extend_existing_plus_mailbox_create",
            "distractor_shape": "already_approved_request_decoy",
            "decisive_evidence_signature": "renew_one_create_one_skip_one_bundle",
        },
        {
            "start_surface": "search_results",
            "start_url_mode": "/corpdesk/search?q=legal%20hold",
            "record_topology": "two_create_bundle",
            "ambiguity_pattern": "paired_compliance_requests_without_export",
            "distractor_shape": "broader_people_export_decoy",
            "decisive_evidence_signature": "legal_hold_plus_payroll_reporting_pair",
        },
        {
            "start_surface": "request_detail",
            "start_url_mode": "first_request_detail",
            "record_topology": "single_create_plus_existing_inflight_neighbor",
            "ambiguity_pattern": "missing_setup_request_with_live_duplicate_neighbor",
            "distractor_shape": "inflight_setup_request_decoy",
            "decisive_evidence_signature": "only_missing_hardware_request_is_actionable",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "no_op_bundle_already_covered",
            "ambiguity_pattern": "all_requested_work_already_open",
            "distractor_shape": "second_intake_decoy",
            "decisive_evidence_signature": "bundle_fully_covered_by_live_requests",
        },
    ],
    "single_case_adjudication": [
        {
            "start_surface": "approval_detail",
            "start_url_mode": "first_approval_detail",
            "record_topology": "single_pending_approval",
            "ambiguity_pattern": "low_scope_access_for_contractor",
            "distractor_shape": "role_name_without_scope_context",
            "decisive_evidence_signature": "temporary_collaboration_policy_fit",
        },
        {
            "start_surface": "approval_queue",
            "record_topology": "single_pending_approval",
            "ambiguity_pattern": "missing_policy_fit_on_repository_access",
            "distractor_shape": "familiar_tooling_name_decoy",
            "decisive_evidence_signature": "role_plan_mismatch_blocks_approval",
        },
        {
            "start_surface": "search_results",
            "start_url_mode": "/corpdesk/search?q=refresh",
            "record_topology": "single_pending_approval",
            "ambiguity_pattern": "hardware_refresh_exceeds_threshold",
            "distractor_shape": "routine_refresh_language_decoy",
            "decisive_evidence_signature": "spend_threshold_exception_rule",
        },
        {
            "start_surface": "approval_detail",
            "start_url_mode": "first_approval_detail",
            "record_topology": "single_pending_approval",
            "ambiguity_pattern": "shared_mailbox_needs_owner_exception",
            "distractor_shape": "team_support_label_decoy",
            "decisive_evidence_signature": "owner_exception_precedence",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "already_processed_assignment_boundary",
            "ambiguity_pattern": "approval_already_resolved_boundary",
            "distractor_shape": "repeat_decision_decoy",
            "decisive_evidence_signature": "processed_approval_blocks_second_review",
        },
    ],
    "queue_sweep_adjudication": [
        {
            "start_surface": "approval_queue",
            "record_topology": "three_pending_approvals",
            "ambiguity_pattern": "mixed_contractor_policy_outcomes",
            "distractor_shape": "similar_role_names_in_queue",
            "decisive_evidence_signature": "contractor_queue_needs_label_specific_judgments",
        },
        {
            "start_surface": "approval_queue",
            "record_topology": "three_pending_approvals",
            "ambiguity_pattern": "analytics_and_engineering_boundary_mix",
            "distractor_shape": "security_review_and_policy_fit_crossed",
            "decisive_evidence_signature": "bucketed_exception_labels_across_queue",
        },
        {
            "start_surface": "filtered_approval_queue",
            "record_topology": "two_pending_plus_one_processed_boundary",
            "ambiguity_pattern": "pending_only_boundary_filter",
            "distractor_shape": "already_processed_neighbor",
            "decisive_evidence_signature": "leave_processed_approval_untouched",
        },
        {
            "start_surface": "search_results",
            "record_topology": "three_pending_approvals",
            "ambiguity_pattern": "mailbox_and_admin_exception_mix",
            "distractor_shape": "query_surface_with_similar_nonpending_records",
            "decisive_evidence_signature": "search_landing_requires_record_disambiguation",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "queue_already_resolved_no_op",
            "ambiguity_pattern": "no_pending_approvals_remaining",
            "distractor_shape": "historic_approval_decoy",
            "decisive_evidence_signature": "assignment_has_no_live_review_work",
        },
    ],
    "single_incident_triage": [
        {
            "start_surface": "incident_queue",
            "record_topology": "single_new_incident",
            "ambiguity_pattern": "major_incident_child_linking",
            "distractor_shape": "similar_outage_neighbor",
            "decisive_evidence_signature": "payroll_close_duplicate_master",
        },
        {
            "start_surface": "service_detail",
            "start_url_mode": "primary_service_detail",
            "record_topology": "single_new_incident",
            "ambiguity_pattern": "service_owner_routing_without_duplicate_link",
            "distractor_shape": "network_wide_issue_decoy",
            "decisive_evidence_signature": "webhook_service_mapping",
        },
        {
            "start_surface": "incident_queue",
            "record_topology": "single_new_incident",
            "ambiguity_pattern": "maintenance_overlap_vs_fresh_failure",
            "distractor_shape": "timing_aligned_rollout_window",
            "decisive_evidence_signature": "tokyo_audio_rollout_window",
        },
        {
            "start_surface": "service_detail",
            "start_url_mode": "primary_service_detail",
            "record_topology": "single_new_incident",
            "ambiguity_pattern": "identity_duplicate_vs_new_outage",
            "distractor_shape": "major_incident_language_decoy",
            "decisive_evidence_signature": "mfa_child_of_existing_master",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "auto_recovered_no_op_boundary",
            "ambiguity_pattern": "recovered_before_triage",
            "distractor_shape": "stale_open_queue_signal",
            "decisive_evidence_signature": "live_state_shows_no_incident_mutation_needed",
        },
    ],
    "incident_sweep_and_recovery": [
        {
            "start_surface": "reports_dashboard",
            "record_topology": "three_incident_sweep_with_mixed_linking",
            "ambiguity_pattern": "finance_cluster_with_major_and_nonmajor_paths",
            "distractor_shape": "same_domain_multi_service_queue",
            "decisive_evidence_signature": "report_surface_requires_cross_record_triage",
        },
        {
            "start_surface": "incident_queue",
            "record_topology": "three_incident_sweep_with_active_mix",
            "ambiguity_pattern": "collaboration_and_remote_access_split",
            "distractor_shape": "similar_delay_symptoms_across_services",
            "decisive_evidence_signature": "queue_contains_multiple_service_families",
        },
        {
            "start_surface": "incident_queue_all",
            "record_topology": "three_incident_sweep_with_full_queue_scan",
            "ambiguity_pattern": "service_health_sweep_requires_filtering_in_scope",
            "distractor_shape": "broad_queue_noise",
            "decisive_evidence_signature": "unfiltered_incident_list_needs_scope_selection",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "two_actionable_plus_one_recovered_boundary",
            "ambiguity_pattern": "recovery_aware_processing_bundle",
            "distractor_shape": "self_healed_alert_neighbor",
            "decisive_evidence_signature": "skip_recovered_process_active_only",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "all_resolved_or_already_linked_no_op",
            "ambiguity_pattern": "zero_actionable_incidents_remaining",
            "distractor_shape": "resolved_neighbors_with_correct_links",
            "decisive_evidence_signature": "assignment_state_blocks_further_triage",
        },
    ],
    "single_request_routing": [
        {
            "start_surface": "request_detail",
            "start_url_mode": "first_request_detail",
            "record_topology": "single_approved_hardware_request",
            "ambiguity_pattern": "replacement_needs_procurement",
            "distractor_shape": "healthy_stock_assumption_decoy",
            "decisive_evidence_signature": "replacement_request_requires_procurement",
        },
        {
            "start_surface": "my_work_queue",
            "record_topology": "single_approved_hardware_request",
            "ambiguity_pattern": "healthy_stock_fulfillment",
            "distractor_shape": "procurement_overreaction_decoy",
            "decisive_evidence_signature": "monitor_can_be_fulfilled_from_stock",
        },
        {
            "start_surface": "search_results",
            "start_url_mode": "/corpdesk/search?q=GitHub",
            "record_topology": "single_approved_access_request",
            "ambiguity_pattern": "renewal_processing_not_new_fulfillment",
            "distractor_shape": "grant_access_again_decoy",
            "decisive_evidence_signature": "renewal_should_be_processed_as_extension",
        },
        {
            "start_surface": "reports_dashboard",
            "start_url_mode": "/corpdesk/reports",
            "record_topology": "single_approved_access_request",
            "ambiguity_pattern": "owner_reroute_for_platform_fulfillment",
            "distractor_shape": "service_desk_completion_decoy",
            "decisive_evidence_signature": "dashboard_workspace_owner_handoff",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "withdrawn_request_no_op_boundary",
            "ambiguity_pattern": "cancelled_before_fulfillment",
            "distractor_shape": "stale_my_work_neighbor",
            "decisive_evidence_signature": "withdrawn_request_blocks_routing",
        },
    ],
    "scarce_resource_allocation": [
        {
            "start_surface": "reports_dashboard",
            "record_topology": "three_request_allocation_bundle",
            "ambiguity_pattern": "mixed_stock_and_procurement_bundle",
            "distractor_shape": "healthy_and_constrained_pool_mix",
            "decisive_evidence_signature": "allocation_decision_depends_on_pool_state",
        },
        {
            "start_surface": "my_work_queue",
            "record_topology": "three_request_allocation_bundle",
            "ambiguity_pattern": "queue_mix_of_extension_and_hardware_paths",
            "distractor_shape": "same_status_different_routing_modes",
            "decisive_evidence_signature": "my_work_queue_contains_multiple_resolution_types",
        },
        {
            "start_surface": "request_detail",
            "start_url_mode": "first_request_detail",
            "record_topology": "three_request_allocation_bundle",
            "ambiguity_pattern": "branch_office_pool_constraint",
            "distractor_shape": "local_stock_visibility_gap",
            "decisive_evidence_signature": "branch_inventory_shortage_requires_procurement_mix",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "two_actionable_plus_one_completed_boundary",
            "ambiguity_pattern": "process_only_open_requests_in_bundle",
            "distractor_shape": "already_completed_neighbor",
            "decisive_evidence_signature": "leave_completed_request_untouched",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "no_actionable_requests_remaining",
            "ambiguity_pattern": "fulfillment_bundle_already_closed",
            "distractor_shape": "historic_queue_entries_decoy",
            "decisive_evidence_signature": "assignment_has_zero_live_routing_work",
        },
    ],
    "single_asset_decision": [
        {
            "start_surface": "asset_detail_hardware_failure",
            "record_topology": "single_asset_single_request",
            "ambiguity_pattern": "warranty_replacement",
            "distractor_shape": "reimage_path_decoy",
            "decisive_evidence_signature": "in_warranty_device_failure",
        },
        {
            "start_surface": "search_results",
            "start_url_mode": "/corpdesk/search?q=Sofia%20Chen",
            "record_topology": "single_asset_single_request",
            "ambiguity_pattern": "refresh_replacement",
            "distractor_shape": "repairable_device_decoy",
            "decisive_evidence_signature": "refresh_eligible_out_of_warranty_device",
            "instruction": "Sofia Chen's laptop is refresh-eligible and out of warranty. Check her asset record for the correct replacement model, then create the right remediation request and submit for review.",
        },
        {
            "start_surface": "reports_dashboard",
            "start_url_mode": "/corpdesk/reports",
            "record_topology": "single_asset_single_request",
            "ambiguity_pattern": "reimage_recovery",
            "distractor_shape": "net_new_replacement_decoy",
            "decisive_evidence_signature": "healthy_hardware_reimage_path",
            "instruction": "Elena Petrova's laptop hardware is healthy, but the operating system keeps corrupting itself. Create the correct remediation request and then submit for review.",
        },
        {
            "start_surface": "asset_detail_move_context",
            "record_topology": "single_asset_single_request",
            "ambiguity_pattern": "office_move_transfer",
            "distractor_shape": "replacement_for_healthy_asset_decoy",
            "decisive_evidence_signature": "healthy_monitor_transfer_for_move",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "already_covered_asset_no_op",
            "ambiguity_pattern": "existing_remediation_in_flight",
            "distractor_shape": "duplicate_remediation_decoy",
            "decisive_evidence_signature": "live_asset_request_blocks_duplicate_intake",
        },
    ],
    "fleet_and_move_planning": [
        {
            "start_surface": "assignment_brief",
            "record_topology": "three_asset_actions_mixed_paths",
            "ambiguity_pattern": "replace_reimage_transfer_bundle",
            "distractor_shape": "single_default_remediation_decoy",
            "decisive_evidence_signature": "portfolio_requires_three_distinct_asset_paths",
        },
        {
            "start_surface": "reports_dashboard",
            "start_url_mode": "/corpdesk/reports",
            "record_topology": "two_create_bundle_with_asset_guardrail",
            "ambiguity_pattern": "new_equipment_without_transfer_shortcut",
            "distractor_shape": "misleading_transfer_candidate_decoy",
            "decisive_evidence_signature": "overflow_desk_needs_new_hardware_not_transfer",
        },
        {
            "start_surface": "search_results",
            "start_url_mode": "/corpdesk/search?q=refresh",
            "record_topology": "two_asset_actions_mixed_recovery_paths",
            "ambiguity_pattern": "refresh_and_recovery_bundle",
            "distractor_shape": "same_device_type_different_remediation_decoy",
            "decisive_evidence_signature": "bundle_needs_refresh_and_reimage_split",
        },
        {
            "start_surface": "search_results",
            "start_url_mode": "/corpdesk/search?q=relocation",
            "record_topology": "two_action_bundle_plus_replacement_guardrail",
            "ambiguity_pattern": "relocation_transfer_without_overreplacement",
            "distractor_shape": "healthy_asset_replacement_decoy",
            "decisive_evidence_signature": "move_bundle_combines_transfer_and_new_dock",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "all_assets_already_covered_no_op",
            "ambiguity_pattern": "every_asset_has_live_remediation",
            "distractor_shape": "portfolio_reopen_decoy",
            "decisive_evidence_signature": "assignment_fully_covered_by_existing_asset_work",
        },
    ],
    "single_target_repair": [
        {
            "start_surface": "reports_dashboard",
            "record_topology": "single_wrong_request_in_cluster",
            "ambiguity_pattern": "inventory_pool_mismatch_repair",
            "distractor_shape": "same_item_neighbor_with_correct_pool",
            "decisive_evidence_signature": "low_stock_report_exposes_single_bad_allocation",
        },
        {
            "start_surface": "search_results",
            "record_topology": "single_wrong_approval_in_cluster",
            "ambiguity_pattern": "missing_owner_exception_repair",
            "distractor_shape": "similar_pending_approvals_with_valid_labels",
            "decisive_evidence_signature": "only_one_approval_lacks_exception_label",
        },
        {
            "start_surface": "service_detail",
            "start_url_mode": "primary_service_detail",
            "record_topology": "single_wrong_incident_in_cluster",
            "ambiguity_pattern": "true_child_link_among_similar_incidents",
            "distractor_shape": "related_finance_incident_noise",
            "decisive_evidence_signature": "payroll_major_incident_has_one_true_child",
        },
        {
            "start_surface": "request_detail",
            "start_url_mode": "first_request_detail",
            "record_topology": "single_wrong_request_in_cluster",
            "ambiguity_pattern": "renewal_repair_without_touching_pending_neighbors",
            "distractor_shape": "similar_access_requests_different_state",
            "decisive_evidence_signature": "only_one_renewal_is_ready_for_repair",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "stale_anomaly_no_op_boundary",
            "ambiguity_pattern": "live_record_already_correct",
            "distractor_shape": "stale_audit_signal_decoy",
            "decisive_evidence_signature": "assignment_invalidated_by_current_state",
        },
    ],
    "cross_record_audit_repair": [
        {
            "start_surface": "approval_queue",
            "record_topology": "two_repairs_plus_one_correct_neighbor",
            "ambiguity_pattern": "approval_audit_with_true_and_false_flags",
            "distractor_shape": "already_policy_compliant_neighbor",
            "decisive_evidence_signature": "repair_only_real_approval_violations",
        },
        {
            "start_surface": "reports_dashboard",
            "record_topology": "two_incident_repairs_plus_similar_neighbor",
            "ambiguity_pattern": "av_incident_cluster_with_one_correct_record",
            "distractor_shape": "lookalike_incident_that_is_already_correct",
            "decisive_evidence_signature": "cross_record_incident_audit_requires_selective_fixing",
        },
        {
            "start_surface": "request_detail",
            "start_url_mode": "first_request_detail",
            "record_topology": "two_request_repairs_plus_correct_neighbor",
            "ambiguity_pattern": "replacement_pool_cleanup",
            "distractor_shape": "visually_similar_request_with_right_pool",
            "decisive_evidence_signature": "only_wrong_allocations_need_pool_correction",
        },
        {
            "start_surface": "search_results",
            "record_topology": "two_request_repairs_plus_pending_neighbor",
            "ambiguity_pattern": "renewal_cleanup_with_boundary_records",
            "distractor_shape": "pending_or_not_ready_neighbor",
            "decisive_evidence_signature": "search_cluster_contains_only_two_true_repairs",
        },
        {
            "start_surface": "assignment_brief",
            "record_topology": "resolved_audit_no_op_boundary",
            "ambiguity_pattern": "live_data_already_resolved_cluster",
            "distractor_shape": "historic_anomaly_decoy",
            "decisive_evidence_signature": "audit_snapshot_no_longer_matches_live_state",
        },
    ],
}


def _legacy_audit_extras(
    *,
    start_surface: str,
    record_topology: str,
    ambiguity_pattern: str,
    distractor_shape: str,
    decisive_evidence_signature: str,
    focal_target_record_ids: list[str],
) -> dict[str, Any]:
    return {
        "start_surface": start_surface,
        "record_topology": record_topology,
        "ambiguity_pattern": ambiguity_pattern,
        "distractor_shape": distractor_shape,
        "decisive_evidence_signature": decisive_evidence_signature,
        "focal_target_record_ids": list(focal_target_record_ids),
    }


def _task_seed_records(task: dict, record_type: str) -> list[dict]:
    if record_type == "brief":
        return list(task.get("setup_config", {}).get("seed_briefs", []))
    return list(task.get("setup_config", {}).get("seed_records", {}).get(f"{record_type}s", []))


def _task_record_examples(task: dict, record_type: str) -> list[dict]:
    return list(task["_audit"]["valid_examples"][0].get(f"{record_type}s", []))


def _first_task_record_id(task: dict, record_type: str) -> str | None:
    for row in _task_seed_records(task, record_type):
        record_id = row.get("record_id")
        if record_id:
            return record_id
    for row in _task_record_examples(task, record_type):
        record_id = row.get("record_id")
        if record_id:
            return record_id
    return None


def _task_primary_service_id(task: dict) -> str | None:
    for evaluator in task.get("eval", []):
        if evaluator.get("evaluator") != "RecordSetStateEvaluator":
            continue
        for record_cfg in evaluator.get("records", []):
            if record_cfg.get("selector", {}).get("record_type") != "incident":
                continue
            for check in record_cfg.get("checks", []):
                if check.get("field") == "linked_service_id":
                    return check.get("value")
    for incident in _task_seed_records(task, "incident"):
        service_id = incident.get("linked_service_id")
        if service_id:
            return service_id
    return None


def _derive_focal_target_record_ids(task: dict) -> list[str]:
    target_ids: list[str] = []
    valid_example = task["_audit"]["valid_examples"][0]
    for bucket in ("requests", "approvals", "incidents"):
        for row in valid_example.get(bucket, []):
            record_id = row.get("record_id")
            if record_id and record_id not in target_ids:
                target_ids.append(record_id)
    if target_ids:
        return target_ids
    for brief in valid_example.get("briefs", []):
        brief_id = brief.get("brief_id") or brief.get("record_id")
        if brief_id:
            return [brief_id]
    for brief in _task_seed_records(task, "brief"):
        brief_id = brief.get("brief_id") or brief.get("record_id")
        if brief_id:
            return [brief_id]
    return []


def _set_single_instruction(task: dict, instruction: str) -> None:
    """Override the task instruction and keep its single explicit_requirement in sync.

    This setter only supports tasks with exactly one explicit_requirement. Any
    task with multiple requirements must use a richer override (otherwise the
    ``test_corpdesk_instruction_mentions_each_explicit_requirement`` contract
    could silently break). Callers that need to rewrite multi-requirement
    tasks should update the requirement texts explicitly.
    """

    requirements = list(task["_audit"].get("explicit_requirements", []))
    if len(requirements) != 1:
        raise ValueError(
            f"_set_single_instruction only supports single-requirement tasks; "
            f"{task.get('task_id', '<unknown>')} has {len(requirements)} "
            "explicit_requirements"
        )
    task["instruction"] = instruction
    requirements[0]["text"] = instruction
    task["_audit"]["explicit_requirements"] = requirements


def _apply_start_url_mode(task: dict, start_url_mode: str | None) -> None:
    if not start_url_mode:
        return
    if start_url_mode.startswith("/corpdesk/"):
        task["start_url"] = start_url_mode
        return
    if start_url_mode == "first_request_detail":
        record_id = _first_task_record_id(task, "request")
        if record_id:
            task["start_url"] = _request_path(record_id)
        return
    if start_url_mode == "first_approval_detail":
        record_id = _first_task_record_id(task, "approval")
        if record_id:
            task["start_url"] = _approval_path(record_id)
        return
    if start_url_mode == "primary_service_detail":
        service_id = _task_primary_service_id(task)
        if service_id:
            task["start_url"] = _service_path(service_id)
        return
    raise ValueError(f"Unknown legacy start_url_mode: {start_url_mode}")


def _append_missing_record_checks(task: dict, *, record_type: str, field_values_by_record: dict[str, dict[str, Any]]) -> None:
    for evaluator in task.get("eval", []):
        if evaluator.get("evaluator") != "RecordSetStateEvaluator":
            continue
        for record_cfg in evaluator.get("records", []):
            selector = record_cfg.get("selector", {})
            if selector.get("record_type") != record_type:
                continue
            record_id = selector.get("record_id")
            if not record_id or record_id not in field_values_by_record:
                continue
            existing_fields = {check.get("field") for check in record_cfg.get("checks", [])}
            for field, value in field_values_by_record[record_id].items():
                if field in existing_fields:
                    continue
                record_cfg.setdefault("checks", []).append({"field": field, "operator": "==", "value": value})


def _inject_brief_scope_evaluator(task: dict) -> None:
    if any(evaluator.get("evaluator") == "NoExtraWorkEvaluator" for evaluator in task.get("eval", [])):
        return
    briefs = _task_seed_records(task, "brief")
    if not briefs:
        return
    brief_ids = [brief.get("brief_id") or brief.get("record_id") for brief in briefs]
    brief_ids = [brief_id for brief_id in brief_ids if brief_id]
    if not brief_ids:
        return
    for evaluator in task.get("eval", []):
        if evaluator.get("evaluator") == "TouchedRecordScopeEvaluator" and evaluator.get("event_types") == ["complete_brief"]:
            return
    insert_at = 1
    for index, evaluator in enumerate(task.get("eval", [])):
        if evaluator.get("evaluator") == "BriefStateEvaluator":
            insert_at = index + 1
            break
    task["eval"].insert(
        insert_at,
        {
            "evaluator": "TouchedRecordScopeEvaluator",
            "allowed_record_ids": brief_ids,
            "event_types": ["complete_brief"],
        },
    )


def _apply_conservative_eval_hardening(tasks: list[dict]) -> None:
    """Keep legacy call sites stable after moving hardening into NoExtraWork.

    Builders now emit semantic target selectors, locked-field preservation, and
    assignment brief scope in a single NoExtraWorkEvaluator. This function is
    intentionally limited to a compatibility fallback for any older task shape.
    """

    for task in tasks:
        _inject_brief_scope_evaluator(task)


def _assert_assignment_driven_tasks_have_brief_scope(tasks: list[dict]) -> None:
    """Ensure every assignment-driven task carries the complete_brief scope guard.

    The hardening step above silently skips tasks that have no seed_briefs, so
    this assertion protects us from a future refactor that drops seed_briefs
    off an assignment-driven task without also dropping the audit label.
    """

    missing: list[str] = []
    for task in tasks:
        audit = task.get("_audit", {})
        if audit.get("workflow_pattern") != "assignment_driven":
            continue
        has_brief_scope = any(
            evaluator.get("evaluator") == "TouchedRecordScopeEvaluator"
            and list(evaluator.get("event_types", [])) == ["complete_brief"]
            for evaluator in task.get("eval", [])
        )
        has_no_extra_scope = any(
            evaluator.get("evaluator") == "NoExtraWorkEvaluator"
            and "complete_brief" in evaluator.get("allowed_event_types", [])
            for evaluator in task.get("eval", [])
        )
        if not (has_brief_scope or has_no_extra_scope):
            missing.append(task["task_id"])
    if missing:
        raise ValueError(
            "assignment_driven tasks missing complete_brief scope evaluator: "
            + ", ".join(missing[:12])
        )


def _apply_legacy_task_refresh(tasks: list[dict]) -> None:
    grouped: dict[str, list[dict]] = {}
    for task in tasks:
        grouped.setdefault(task["_audit"]["subfamily"], []).append(task)

    for subfamily, specs in LEGACY_REFRESH_SPECS.items():
        group = grouped.get(subfamily, [])
        if len(group) != len(specs):
            raise ValueError(f"Legacy refresh expected {len(specs)} tasks for {subfamily}, got {len(group)}")
        for task, spec in zip(group, specs):
            _apply_start_url_mode(task, spec.get("start_url_mode"))
            if spec.get("instruction"):
                _set_single_instruction(task, spec["instruction"])
            task["_audit"].update(
                _legacy_audit_extras(
                    start_surface=spec["start_surface"],
                    record_topology=spec["record_topology"],
                    ambiguity_pattern=spec["ambiguity_pattern"],
                    distractor_shape=spec["distractor_shape"],
                    decisive_evidence_signature=spec["decisive_evidence_signature"],
                    focal_target_record_ids=_derive_focal_target_record_ids(task),
                )
            )


def _lint_legacy_diversity(tasks: list[dict]) -> None:
    legacy_tasks = [task for task in tasks if int(task["task_id"].rsplit("_", 1)[-1]) <= 60]
    diversity_fields = [
        "decisive_evidence_signature",
        "record_topology",
        "ambiguity_pattern",
        "distractor_shape",
        "start_surface",
    ]
    missing: list[str] = []
    for task in legacy_tasks:
        audit = task["_audit"]
        for field in [*diversity_fields, "focal_target_record_ids"]:
            if field not in audit:
                missing.append(f"{task['task_id']} missing {field}")
    if missing:
        raise ValueError("Legacy diversity metadata is incomplete: " + "; ".join(missing[:12]))

    grouped: dict[tuple[str, str], list[dict]] = {}
    for task in legacy_tasks:
        key = (task["_audit"]["task_role"], task["_audit"]["subfamily"])
        grouped.setdefault(key, []).append(task)

    problems: list[str] = []
    for key, group in grouped.items():
        surfaces = {task["_audit"]["start_surface"] for task in group}
        topologies = {task["_audit"]["record_topology"] for task in group}
        ambiguities = {task["_audit"]["ambiguity_pattern"] for task in group}
        if len(surfaces) < 3:
            problems.append(f"{key} covers only {len(surfaces)} start surfaces")
        if len(topologies) < 2:
            problems.append(f"{key} covers only {len(topologies)} record topologies")
        if len(ambiguities) < 2:
            problems.append(f"{key} covers only {len(ambiguities)} ambiguity patterns")
        for index, left in enumerate(group):
            for right in group[index + 1 :]:
                differences = sum(left["_audit"][field] != right["_audit"][field] for field in diversity_fields)
                if differences < 2:
                    problems.append(f"{left['task_id']} vs {right['task_id']} in {key} differ on only {differences} diversity fields")
    if problems:
        raise ValueError("Legacy diversity lint failed: " + "; ".join(problems[:12]))

    seen_targets: dict[str, str] = {}
    for task in legacy_tasks:
        for record_id in task["_audit"].get("focal_target_record_ids", []):
            if record_id in seen_targets:
                raise ValueError(f"Legacy leakage lint failed: {record_id} reused by {seen_targets[record_id]} and {task['task_id']}")
            seen_targets[record_id] = task["task_id"]


def build_frozen_tasks_v1() -> list[dict]:
    tasks = [
        *_build_policy_tasks_v2(),
        *_build_approval_tasks_v2(),
        *_build_incident_tasks_v2(),
        *_build_fulfillment_tasks_v2(),
        *_build_asset_tasks_v2(),
        *_build_repair_tasks_v2(),
    ]
    _apply_legacy_task_refresh(tasks)
    _apply_conservative_eval_hardening(tasks)
    assert len(tasks) == 60, len(tasks)
    assert [task["task_id"] for task in tasks] == [f"corpdesk_v1_{index:03d}" for index in range(1, 61)]
    return tasks


def build_expansion_tasks_v2() -> list[dict]:
    tasks = [
        *_build_policy_expansion_tasks_v2(),
        *_build_approval_expansion_tasks_v2(),
        *_build_incident_expansion_tasks_v2(),
        *_build_fulfillment_expansion_tasks_v2(),
        *_build_asset_expansion_tasks_v2(),
        *_build_repair_expansion_tasks_v2(),
    ]
    _apply_conservative_eval_hardening(tasks)
    assert len(tasks) == 72, len(tasks)
    assert [task["task_id"] for task in tasks] == [f"corpdesk_v1_{index:03d}" for index in range(61, 133)]
    assert all(task["_audit"]["feasibility"] == "feasible" for task in tasks)
    return tasks


def build_scenario_registry_v2() -> list[dict]:
    registry: list[dict] = []
    for task in build_frozen_tasks_v1():
        registry.append(
            {
                "task_id": task["task_id"],
                "task_role": task["_audit"]["task_role"],
                "subfamily": task["_audit"]["subfamily"],
                "source": "frozen_v1",
                "task": task,
            }
        )
    for task in build_expansion_tasks_v2():
        registry.append(
            {
                "task_id": task["task_id"],
                "task_role": task["_audit"]["task_role"],
                "subfamily": task["_audit"]["subfamily"],
                "source": "curated_expansion",
                "task": task,
            }
        )
    return registry


def _lint_expansion_diversity(tasks: list[dict]) -> None:
    expansion_tasks = [task for task in tasks if task["_audit"].get("expansion_pack") == "corpdesk_v1_expansion"]
    diversity_fields = [
        "decisive_evidence_signature",
        "record_topology",
        "ambiguity_pattern",
        "distractor_shape",
        "start_surface",
    ]
    missing = []
    for task in expansion_tasks:
        audit = task["_audit"]
        for field in diversity_fields:
            if not audit.get(field):
                missing.append(f"{task['task_id']} missing {field}")
    if missing:
        raise ValueError("Expansion diversity metadata is incomplete: " + "; ".join(missing[:12]))

    grouped: dict[tuple[str, str], list[dict]] = {}
    for task in expansion_tasks:
        key = (task["_audit"]["task_role"], task["_audit"]["subfamily"])
        grouped.setdefault(key, []).append(task)

    problems: list[str] = []
    for (role, subfamily), group in grouped.items():
        for index, left in enumerate(group):
            for right in group[index + 1 :]:
                left_audit = left["_audit"]
                right_audit = right["_audit"]
                differences = sum(left_audit[field] != right_audit[field] for field in diversity_fields)
                if differences < 2:
                    problems.append(f"{left['task_id']} vs {right['task_id']} in {role}/{subfamily} differ on only {differences} diversity fields")
    if problems:
        raise ValueError("Expansion diversity lint failed: " + "; ".join(problems[:12]))


def _lint_expansion_leakage(tasks: list[dict]) -> None:
    expansion_tasks = [task for task in tasks if task["_audit"].get("expansion_pack") == "corpdesk_v1_expansion"]
    primary_employee_counts: dict[str, int] = {}
    target_counts: dict[str, int] = {}

    for task in expansion_tasks:
        audit = task["_audit"]
        primary = audit.get("primary_focal_employee_name")
        if primary:
            primary_employee_counts[primary] = primary_employee_counts.get(primary, 0) + 1
        for record_id in audit.get("focal_target_record_ids", []):
            target_counts[record_id] = target_counts.get(record_id, 0) + 1

    employee_reuse = [f"{name} used {count} times" for name, count in sorted(primary_employee_counts.items()) if count > 2]
    target_reuse = [f"{record_id} used {count} times" for record_id, count in sorted(target_counts.items()) if count > 1]
    if employee_reuse or target_reuse:
        problems = employee_reuse + target_reuse
        raise ValueError("Expansion leakage lint failed: " + "; ".join(problems[:12]))


def build_tasks_v2() -> list[dict]:
    registry = build_scenario_registry_v2()
    tasks = [deepcopy(entry["task"]) for entry in registry]
    assert len(tasks) == 132, len(tasks)
    assert [task["task_id"] for task in tasks] == [f"corpdesk_v1_{index:03d}" for index in range(1, 133)]
    assert tasks[:60] == build_frozen_tasks_v1()
    _lint_legacy_diversity(tasks)
    _lint_expansion_diversity(tasks)
    _lint_expansion_leakage(tasks)
    _assert_assignment_driven_tasks_have_brief_scope(tasks)
    return tasks


def _parse_task_bound(value: str) -> int:
    if value.startswith("corpdesk_v1_"):
        return int(value.rsplit("_", 1)[-1])
    return int(value)


def _select_tasks(tasks: list[dict], *, start_id: int, end_id: int, role: str | None) -> list[dict]:
    selected = []
    for task in tasks:
        task_num = int(task["task_id"].rsplit("_", 1)[-1])
        if task_num < start_id or task_num > end_id:
            continue
        if role is not None and task["_audit"]["task_role"] != role:
            continue
        selected.append(task)
    if not selected:
        raise ValueError("No tasks matched the requested --start-id/--end-id/--role filter")
    return selected


def build_hidden_info_v2() -> list[dict]:
    protocols = [
        ("access-request-routing-matrix", "Access routing depends on existing entitlements, exact access scope, and whether the request should modify an existing path or create a new one.", "Protocol article plus employee access state, catalog paths, and request records."),
        ("asset-remediation-decision-tree", "Asset decisions distinguish replacement, reimage, transfer, new equipment, and no-op boundaries from surface-level hardware language.", "Asset records, employee hardware context, catalog paths, and remediation protocol rules."),
        ("approval-exception-matrix", "Approval outcomes depend on business exception labels and precedence rather than direct status tokens alone.", "Approval queue records, linked requests, UI reason labels, and the approval protocol article."),
        ("incident-triage-linking-matrix", "Incident triage requires service evidence, CI evidence, duplicate/parent linking, maintenance awareness, and recovery-aware no-op handling.", "Incident records, service details, maintenance windows, and triage protocol rules."),
        ("fulfillment-allocation-reroute-matrix", "Fulfillment distinguishes stock fulfillment, procurement, extension processing, reroute-to-owner, and no-op handling for cancelled or closed requests.", "Request records, inventory pools, reports, and fulfillment protocol rules."),
        ("record-repair-audit-playbook", "Repair tasks require selecting the truly bad record from a suspicious cluster and leaving already-correct or stale neighbors untouched.", "Search, reports, clustered seed records, and scoped repair evaluation."),
        ("entitlement-change-and-renewal-guide", "Entitlement changes distinguish renewal, extension, adjacent entitlement gaps, and broader-access overreach.", "Employee profiles, existing-access evidence, catalog paths, and access-change protocol rules."),
        ("role-transition-access-packaging", "Role transitions require packaging the minimal set of new access requests while excluding near-miss broader or already-covered access.", "Assignment briefs, employee role context, catalog items, and role-transition guidance."),
        ("conflicting-signal-resolution-guide", "Approval decisions resolve crossed signals such as policy fit, security review, owner exceptions, and already-processed records.", "Approval records, linked request context, and conflict-resolution guidance."),
        ("mixed-queue-boundary-judgment-guide", "Mixed queues require acting only on pending in-scope records while skipping approved, processed, or boundary-only neighbors.", "Approval queues, request state, and mixed-queue boundary guidance."),
        ("dependency-disambiguation-runbook", "Incident handling requires distinguishing duplicate, parent, service-owner, CI, and recovery dependencies from similar surface symptoms.", "Incident clusters, service records, CI evidence, and dependency-disambiguation guidance."),
        ("maintenance-and-rollout-triage-guide", "Maintenance triage identifies symptoms caused by active rollout windows and separates them from fresh failures.", "Maintenance windows, service details, incident timing, and rollout triage guidance."),
        ("constrained-multi-pool-allocation", "Allocation tasks require selecting the correct constrained pool while respecting quantity, site, model, and procurement boundaries.", "Inventory pools, approved request records, reports, and multi-pool allocation guidance."),
        ("blocker-aware-fulfillment-recovery-guide", "Fulfillment recovery requires processing actionable blockers while skipping cancelled, completed, recovered, or owner-blocked work.", "Request queues, blocker fields, assignment briefs, and recovery guidance."),
        ("reassignment-and-redeployment-planning", "Redeployment planning distinguishes transfer, reassignment, move context, and no-new-equipment boundaries.", "Asset ownership records, employee move context, assignment briefs, and redeployment guidance."),
        ("warranty-refresh-tradeoff-guide", "Warranty and refresh decisions distinguish replacement, reimage, warranty repair, and transfer tradeoffs.", "Asset details, warranty state, incident history, and refresh tradeoff guidance."),
        ("lineage-consistency-repair-guide", "Lineage repair requires keeping request, approval, incident, and pool relationships internally consistent while touching only broken records.", "Linked records, pool lineage, approval/request sync, and consistency repair guidance."),
        ("cross-queue-selective-correction-guide", "Cross-queue correction requires repairing only the records whose state conflicts with the governing evidence across multiple queues.", "Reports, mixed queues, linked records, and selective correction guidance."),
    ]
    return [
        {
            "id": f"corp_v2_atom_{index:03d}",
            "type": "protocol",
            "description": description,
            "affects": {"protocol_slug": slug},
            "data_mechanism": mechanism,
        }
        for index, (slug, description, mechanism) in enumerate(protocols, start=1)
    ]


def build_oracle_specs(tasks: list[dict]) -> list[dict]:
    specs: list[dict] = []
    for task in tasks:
        audit = task["_audit"]
        valid = audit["valid_examples"][0]
        seen: set[str] = set()
        allowed_scope: list[str] = []
        for event in valid.get("event_log", []):
            if event.get("event_type") == "finish_task":
                continue
            event_record_ids = [
                event.get("target_record_id"),
                *event.get("touched_record_ids", []),
                *event.get("created_record_ids", []),
            ]
            for record_id in event_record_ids:
                if not record_id:
                    continue
                if record_id in seen:
                    continue
                seen.add(record_id)
                allowed_scope.append(record_id)
        specs.append(
            {
                "task_id": task["task_id"],
                "start_url": task["start_url"],
                "task_role": audit["task_role"],
                "subfamily": audit["subfamily"],
                "action_type": audit["action_type"],
                "workflow_pattern": audit["workflow_pattern"],
                "feasibility": audit["feasibility"],
                "decisive_protocol": audit["decisive_protocol"],
                "target_record_count": audit["target_record_count"],
                "allowed_mutation_scope": allowed_scope,
                "expected_event_types": [event["event_type"] for event in valid.get("event_log", [])],
                "expected_final_state": {
                    key: deepcopy(valid[key])
                    for key in ("requests", "approvals", "incidents", "briefs", "inventory_reservations")
                    if key in valid
                },
            }
        )
    return specs
def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the CorpDesk v2 benchmark data and curated task pack.")
    parser.add_argument("--start-id", default="1", help="First task id to export, either as an integer like 61 or a full id like corpdesk_v1_061.")
    parser.add_argument("--end-id", default="132", help="Last task id to export, either as an integer like 132 or a full id like corpdesk_v1_132.")
    parser.add_argument("--role", default=None, help="Optional task_role filter to export only one role's tasks.")
    args = parser.parse_args()

    start_id = _parse_task_bound(str(args.start_id))
    end_id = _parse_task_bound(str(args.end_id))
    if start_id > end_id:
        raise ValueError("--start-id must be less than or equal to --end-id")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (TASKS_PATH.parent).mkdir(parents=True, exist_ok=True)

    knowledge_articles = build_knowledge_articles_v2(CATALOG_BY_ID, SERVICES_BY_ID)
    all_tasks = build_tasks_v2()
    if args.role is not None:
        valid_roles = sorted({task["_audit"]["task_role"] for task in all_tasks})
        if args.role not in valid_roles:
            raise ValueError(f"Unknown role {args.role!r}. Valid roles: {', '.join(valid_roles)}")
    tasks = _select_tasks(all_tasks, start_id=start_id, end_id=end_id, role=args.role)
    hidden_info = build_hidden_info_v2()
    oracle_specs = build_oracle_specs(tasks)

    write_json(DATA_DIR / "employees.json", EMPLOYEES)
    write_json(DATA_DIR / "teams.json", TEAM_DEFS)
    write_json(DATA_DIR / "services.json", SERVICES)
    write_json(DATA_DIR / "assets.json", ASSETS)
    write_json(DATA_DIR / "cmdb_relationships.json", CMDB_RELATIONSHIPS)
    write_json(DATA_DIR / "catalog_items.json", CATALOG_ITEMS)
    write_json(DATA_DIR / "knowledge_articles.json", knowledge_articles)
    write_json(DATA_DIR / "requests_seed.json", REQUESTS_SEED)
    write_json(DATA_DIR / "incidents_seed.json", INCIDENTS_SEED)
    write_json(DATA_DIR / "approvals_seed.json", APPROVALS_SEED)
    write_json(DATA_DIR / "inventory.json", INVENTORY)
    write_json(DATA_DIR / "maintenance_windows.json", MAINTENANCE_WINDOWS)
    write_json(ORACLE_PATH, oracle_specs)
    (DATA_DIR / "hidden_info.yaml").write_text(yaml.safe_dump(hidden_info, sort_keys=False), encoding="utf-8")
    TASKS_PATH.write_text(yaml.safe_dump(tasks, sort_keys=False, width=120), encoding="utf-8")

    print(f"Wrote CorpDesk v2 data to {DATA_DIR}")
    print(f"Employees: {len(EMPLOYEES)}")
    print(f"Services: {len(SERVICES)}")
    print(f"Assets: {len(ASSETS)}")
    print(f"Catalog items: {len(CATALOG_ITEMS)}")
    print(f"Knowledge articles: {len(knowledge_articles)}")
    print(f"Requests: {len(REQUESTS_SEED)}")
    print(f"Incidents: {len(INCIDENTS_SEED)}")
    print(f"Approvals: {len(APPROVALS_SEED)}")
    print(f"Tasks written: {len(tasks)}")
    print(f"Task range: corpdesk_v1_{start_id:03d} to corpdesk_v1_{end_id:03d}")
    if args.role:
        print(f"Role filter: {args.role}")


if __name__ == "__main__":
    main()
