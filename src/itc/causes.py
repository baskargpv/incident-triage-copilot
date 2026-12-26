"""Root-cause catalogue for the synthetic ITSM data generator.

Everything here is invented. Names are generic on purpose: no employer systems,
hostnames, groups or tool names. Citrix, FSLogix, NVIDIA, Outlook, OneDrive and
GPO are public product or technology names.

A *root cause* is why the incident happened. A *resolution action* is what the
agent did to close it. The mapping is many-to-many (see ``actions``), so a
resolution action alone never gives away the root cause.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SERVICES = [
    "Virtual Desktop - Standard",
    "Virtual Desktop - Lite",
    "Virtual Desktop - GPU",
    "Application Delivery Client",
    "Virtual Desktop Platform",
]

GROUPS = [
    "Desktop Support L1",
    "Desktop Support L2",
    "Platform Engineering",
    "Identity & Access",
    "Messaging Support",
]

# Severity profiles: probability of P1 / P2 / P3 / P4.
SEVERITY = {
    "high": [0.05, 0.45, 0.40, 0.10],
    "med": [0.01, 0.20, 0.55, 0.24],
    "low": [0.00, 0.05, 0.35, 0.60],
}

# What the agent did, in the closing note. {vm} is filled in at generation time.
ACTION_NOTES: dict[str, list[str]] = {
    "VDI Restart": [
        "Restarted {vm}; user confirmed the desktop is accessible again.",
        "Rebooted {vm} from the console and verified a clean login.",
        "Forced a restart of {vm}; session launched normally afterwards.",
    ],
    "Server Restart": [
        "Restarted the hosting server for {vm}; machines re-registered.",
        "Rebooted the host and checked that all desktops came back healthy.",
        "Cycled the host server; {vm} became available again.",
    ],
    "VDA Reinstallation": [
        "Reinstalled the desktop agent on {vm}; machine registered with the broker.",
        "Removed and reinstalled the agent on {vm}; registration is healthy.",
        "Re-deployed the agent package on {vm} and confirmed registration.",
    ],
    "Profile Reset": [
        "Reset the user profile container for {vm}; user logged in without errors.",
        "Renamed the damaged profile and let a fresh one build on next login.",
        "Recreated the profile container; settings restored from the last backup.",
    ],
    "Network Remediation": [
        "Moved {vm} to a new subnet; it received an address and registered.",
        "Network team freed up addresses in the pool; {vm} re-registered.",
        "Extended the DHCP scope and renewed the lease on {vm}.",
    ],
    "Driver Reinstall": [
        "Reinstalled the GPU driver on {vm}; the card is now detected.",
        "Rolled out the correct graphics driver build to {vm} and rebooted it.",
        "Re-applied the vGPU profile and driver on {vm}; application is stable.",
    ],
    "VDI Upgrade": [
        "Upgraded {vm} to the larger specification; user confirmed better performance.",
        "Increased CPU, memory and disk on {vm} as requested.",
        "Resized {vm} to the next tier and extended the system disk.",
    ],
    "Config Change": [
        "Changed the power setting on {vm} so it stays running as requested.",
        "Applied the always-on setting to {vm} and verified it survives logoff.",
        "Updated the machine schedule for {vm}; confirmed with the user.",
    ],
    "GPO Update": [
        "Updated the group policy and verified it applied on {vm}.",
        "Pushed the policy change to the desktop OU; checked with gpresult.",
        "Amended the policy object after approval; change confirmed on {vm}.",
    ],
    "IDM Role Assignment": [
        "Assigned the missing role in the identity system; access works after re-login.",
        "Added the user to the required group; confirmed access to {vm}.",
        "Granted the requested access after approval and verified the login.",
    ],
    "Outlook Repair": [
        "Repaired the mail profile and rebuilt the cache; Outlook opens normally.",
        "Recreated the Outlook profile and re-added the mailbox.",
        "Cleared the local cache and re-synced the mailbox successfully.",
    ],
    "Workspace Settings Reset": [
        "Reset the client app settings and refreshed the app list.",
        "Cleared the client cache and re-added the account; apps visible again.",
        "Reset the workspace client configuration; user confirmed it works.",
    ],
    "VDI Deletion": [
        "Deleted {vm} after owner confirmation and released the licence.",
        "Removed {vm} and cancelled the associated subscription.",
        "Decommissioned {vm} and updated the asset record.",
    ],
    "Guidance Provided": [
        "Explained the steps to the user and shared the knowledge article.",
        "Walked the user through the procedure; no change needed on the platform.",
        "Provided guidance and a how-to link; user confirmed it is clear.",
    ],
    "Auto-resolved": [
        "Condition cleared without intervention; closed after monitoring check.",
        "No action required; issue did not recur within the observation window.",
        "Closed as self-recovered; metrics returned to normal.",
    ],
    "Patch Rollback": [
        "Rolled back the faulty update on the affected machines; desktops visible again.",
        "Uninstalled the latest patch from {vm} and re-registered it.",
        "Reverted the update on the image and redeployed the desktops.",
    ],
}


@dataclass(frozen=True)
class Cause:
    id: str
    name: str
    share: float  # relative share of baseline volume
    inquiry_prob: float  # P(category == "Inquiry / Help")
    severity: str
    median_hours: float  # median time to resolve (P3, no reassignments)
    reassign_mean: float
    group: str
    services: tuple[float, float, float, float, float]  # weights, order of SERVICES
    selfservice: bool  # could a self-service agent plausibly resolve it
    kb_id: str
    kb_title: str
    actions: dict[str, float]
    short: list[str]
    detail: list[str]
    findings: list[str] = field(default_factory=list)


CAUSES: list[Cause] = [
    Cause(
        id="RC01", name="IP address pool exhausted", share=0.06, inquiry_prob=0.05,
        severity="high", median_hours=20, reassign_mean=2.0, group="Platform Engineering",
        services=(0.2, 0.15, 0.1, 0.0, 0.55), selfservice=False,
        kb_id="KB0101", kb_title="Desktops unregistered: check address pool and VLAN capacity",
        actions={"Network Remediation": 0.70, "VDI Restart": 0.20, "Server Restart": 0.10},
        short=[
            "{vm} unregistered, not getting an IP address",
            "Desktops not fetching an IP from DHCP",
            "Cannot connect to {vm}; shows unregistered",
            "New desktops stuck unregistered after provisioning",
            "{vm} has a 169.254 address and no network",
            "Several users report no desktop available, subnet looks full",
        ],
        detail=[
            "Started this morning for several users.",
            "The desktop NIC has no valid lease.",
            "The broker lists the machine as unregistered.",
            "It began after a batch of new desktops was created.",
            "Rebooting did not help.",
            "Looks like it is not limited to one person.",
        ],
        findings=[
            "Root cause: address pool on the desktop subnet was exhausted.",
            "Root cause: stale leases filled the DHCP scope.",
        ],
    ),
    Cause(
        id="RC02", name="Corrupt user profile", share=0.09, inquiry_prob=0.10,
        severity="med", median_hours=24, reassign_mean=1.2, group="Desktop Support L2",
        services=(0.35, 0.25, 0.1, 0.1, 0.2), selfservice=True,
        kb_id="KB0102", kb_title="Profile container errors: reset a corrupted profile",
        actions={"Profile Reset": 0.85, "VDI Restart": 0.15},
        short=[
            "User profile not loaded properly in session",
            "Corrupt profile container on {vm}",
            "The user profile service failed the sign-in",
            "Temporary profile loaded, files and settings missing",
            "Desktop settings reset at every login",
            "Login takes forever and then shows a profile error",
        ],
        detail=[
            "Desktop icons and wallpaper are back to default.",
            "A message says the profile cannot be loaded.",
            "Documents seem to be missing from the desktop.",
            "It worked fine yesterday.",
            "Logging off and on again made no difference.",
            "Only this user is affected.",
        ],
        findings=[
            "Root cause: profile container was corrupted after an unclean logoff.",
            "Root cause: profile disk reached its size limit and failed to mount cleanly.",
        ],
    ),
    Cause(
        id="RC03", name="Desktop agent unregistered", share=0.08, inquiry_prob=0.04,
        severity="high", median_hours=14, reassign_mean=1.6, group="Platform Engineering",
        services=(0.3, 0.2, 0.1, 0.0, 0.4), selfservice=False,
        kb_id="KB0103", kb_title="Agent not registered: restart services or reinstall the agent",
        actions={"VDA Reinstallation": 0.50, "Server Restart": 0.30, "VDI Restart": 0.20},
        short=[
            "Virtual desktop agent is unregistered",
            "{vm} stuck in maintenance mode and unregistered",
            "Broker reports agent not communicating on {vm}",
            "Desktop shows as unavailable in the console",
            "Agent service stopped on {vm}",
            "Cannot connect to {vm}; agent unregistered",
        ],
        detail=[
            "The machine is powered on but the broker cannot reach it.",
            "Agent service is not running.",
            "Registration state has been bad for hours.",
            "No recent changes that I know of.",
            "Other machines on the same host look fine.",
            "User cannot launch the desktop at all.",
        ],
        findings=[
            "Root cause: agent lost its registration after a service crash.",
            "Root cause: agent version mismatch with the broker.",
        ],
    ),
    Cause(
        id="RC04", name="GPU driver or vGPU not available", share=0.05, inquiry_prob=0.05,
        severity="med", median_hours=30, reassign_mean=2.0, group="Platform Engineering",
        services=(0.0, 0.0, 0.9, 0.0, 0.1), selfservice=False,
        kb_id="KB0104", kb_title="GPU not detected: reinstall driver and re-apply vGPU profile",
        actions={"Driver Reinstall": 0.75, "Server Restart": 0.15, "VDI Upgrade": 0.10},
        short=[
            "vGPU not detected in Windows",
            "CAD application crashes, GPU missing",
            "GPU stability issue in 3D design software",
            "Graphics driver missing after rebuild on {vm}",
            "Rendering extremely slow, no hardware acceleration",
            "Display adapter shows basic driver only",
        ],
        detail=[
            "The design tool closes by itself when loading a large model.",
            "Device manager does not list the graphics card.",
            "Started after the desktop was rebuilt.",
            "Works on my colleague's desktop.",
            "Frame rate is very low.",
            "I need this for a customer deadline.",
        ],
        findings=[
            "Root cause: driver was missing after the image rebuild.",
            "Root cause: vGPU profile was not attached to the machine.",
        ],
    ),
    Cause(
        id="RC05", name="Desktop under-sized for workload", share=0.07, inquiry_prob=0.45,
        severity="low", median_hours=26, reassign_mean=0.8, group="Desktop Support L2",
        services=(0.4, 0.25, 0.15, 0.0, 0.2), selfservice=False,
        kb_id="KB0105", kb_title="Performance and capacity: right-size CPU, memory and disk",
        actions={"VDI Upgrade": 0.85, "Config Change": 0.10, "Guidance Provided": 0.05},
        short=[
            "Request to increase RAM/CPU for my desktop",
            "{vm} running slow with high CPU and memory",
            "Applications freezing, memory at 95%",
            "Need more storage space on {vm}",
            "Desktop too slow for large spreadsheet models",
            "Disk full on the C: drive",
        ],
        detail=[
            "The task manager shows memory almost full.",
            "My workload has grown over the last months.",
            "I am only getting this when I open several large files.",
            "Please advise on the options and cost.",
            "Fans on my own laptop are fine, so it is the desktop.",
            "Temporary files keep filling the disk.",
        ],
        findings=[
            "Root cause: specification was too small for the user's workload.",
            "Root cause: disk allocation was too low for the data volume.",
        ],
    ),
    Cause(
        id="RC06", name="Hung or frozen desktop session", share=0.12, inquiry_prob=0.04,
        severity="med", median_hours=8, reassign_mean=0.6, group="Desktop Support L1",
        services=(0.35, 0.25, 0.1, 0.2, 0.1), selfservice=True,
        kb_id="KB0106", kb_title="Black screen or frozen session: restart the desktop",
        actions={"VDI Restart": 0.75, "Server Restart": 0.15, "VDA Reinstallation": 0.10},
        short=[
            "Black screen after login on {vm}",
            "Session frozen, nothing responds to clicks",
            "Unable to connect to {vm}, stuck on loading screen",
            "Desktop not responding, connection error 2064",
            "Cannot start desktop error in the client",
            "Desktop launch hangs at the please-wait screen",
        ],
        detail=[
            "I can see the cursor but nothing else.",
            "It was working an hour ago.",
            "I tried to reconnect three times.",
            "Other applications on my laptop are fine.",
            "The error appears right after I enter my credentials.",
            "Only my desktop is affected.",
        ],
        findings=[
            "Root cause: session hung after a display driver stall.",
            "Root cause: desktop was holding a stale disconnected session.",
        ],
    ),
    Cause(
        id="RC07", name="Power policy shuts down machine", share=0.05, inquiry_prob=0.55,
        severity="low", median_hours=20, reassign_mean=0.8, group="Desktop Support L2",
        services=(0.4, 0.15, 0.2, 0.0, 0.25), selfservice=False,
        kb_id="KB0107", kb_title="Always-on desktops: request and apply the power schedule",
        actions={"Config Change": 0.90, "VDI Restart": 0.10},
        short=[
            "Power options turning off the VM after logout",
            "Request to run the VM 24/7 for scheduled jobs",
            "Need desktop always on for bot execution",
            "Overnight batch stopped, the machine was shut down",
            "Disable auto shutdown on {vm}",
            "VM powered off while a long simulation was running",
        ],
        detail=[
            "The job runs every night and must not be interrupted.",
            "I found the machine switched off in the morning.",
            "Our process owner has approved this.",
            "This also happened last week.",
            "It is a recurring request for the whole team.",
            "Please confirm the cost impact.",
        ],
        findings=[
            "Root cause: default idle power policy stopped the machine after logoff.",
            "Root cause: machine was on the standard schedule, not the always-on one.",
        ],
    ),
    Cause(
        id="RC08", name="Missing access role", share=0.08, inquiry_prob=0.50,
        severity="low", median_hours=18, reassign_mean=1.4, group="Identity & Access",
        services=(0.3, 0.2, 0.1, 0.2, 0.2), selfservice=False,
        kb_id="KB0108", kb_title="Access requests: roles, approvals and group membership",
        actions={"IDM Role Assignment": 0.90, "Guidance Provided": 0.10},
        short=[
            "Requesting login access to {vm} for a new team member",
            "Unable to access resources due to a missing role",
            "Need to add user to the {srv} group",
            "Access change needed for a technical account",
            "How to request temporary admin rights",
            "New joiner cannot see any desktop in the portal",
        ],
        detail=[
            "The manager has already approved the request.",
            "They started on Monday and cannot log in.",
            "I get an access denied message.",
            "The same role worked for the previous team member.",
            "Please advise which form to use.",
            "This is needed before the end of the week.",
        ],
        findings=[
            "Root cause: required role had not been assigned in the identity system.",
            "Root cause: approval was complete but provisioning had not run.",
        ],
    ),
    Cause(
        id="RC09", name="Outlook profile or cache problem", share=0.08, inquiry_prob=0.10,
        severity="med", median_hours=16, reassign_mean=1.3, group="Messaging Support",
        services=(0.3, 0.3, 0.05, 0.3, 0.05), selfservice=True,
        kb_id="KB0109", kb_title="Outlook issues in the session: repair profile and rebuild cache",
        actions={"Outlook Repair": 0.70, "Profile Reset": 0.20, "VDI Restart": 0.10},
        short=[
            "Outlook not responding in the session",
            "Outlook fails to open and shows disconnected",
            "Outlook profile corrupted after an update",
            "Unable to open encrypted emails",
            "Shared mailbox not loading in Outlook",
            "Search is not working in Outlook",
        ],
        detail=[
            "Mail works fine on my phone.",
            "The status bar says disconnected.",
            "It started after the latest update.",
            "I tried closing and reopening the application.",
            "Calendar entries are not showing either.",
            "Only affects the desktop, not web mail.",
        ],
        findings=[
            "Root cause: local mail cache was corrupted.",
            "Root cause: mail profile was damaged during an update.",
        ],
    ),
    Cause(
        id="RC10", name="Client app cache or settings", share=0.09, inquiry_prob=0.20,
        severity="low", median_hours=10, reassign_mean=0.7, group="Desktop Support L1",
        services=(0.0, 0.05, 0.0, 0.9, 0.05), selfservice=True,
        kb_id="KB0110", kb_title="Workspace client problems: reset settings and refresh apps",
        actions={"Workspace Settings Reset": 0.80, "Guidance Provided": 0.20},
        short=[
            "Workspace app is blank, no apps showing",
            "Client stuck at retrieving the launch file",
            "Resolution and DPI issues in the client",
            "Camera or headset not working inside the session",
            "Client app crashes at launch",
            "A published application is missing from the workspace",
        ],
        detail=[
            "I am working from home on my own laptop.",
            "Logging in again shows an empty list.",
            "It looks very small on my second monitor.",
            "Other colleagues can see their apps.",
            "I tried reinstalling the client already.",
            "Started after my laptop was updated.",
        ],
        findings=[
            "Root cause: stale client cache after an app update.",
            "Root cause: local client settings were corrupted.",
        ],
    ),
    Cause(
        id="RC11", name="Policy change or hardening request", share=0.04, inquiry_prob=0.45,
        severity="low", median_hours=40, reassign_mean=1.8, group="Platform Engineering",
        services=(0.3, 0.1, 0.1, 0.0, 0.5), selfservice=False,
        kb_id="KB0111", kb_title="Group policy requests: approval and rollout process",
        actions={"GPO Update": 0.90, "Config Change": 0.10},
        short=[
            "Request to disable clipboard sharing via group policy",
            "Update policy to disable the power button on {vm}",
            "Security scan flagged weak TLS settings on {vm}",
            "Need the drive mapping policy changed",
            "Hardening baseline needs to be applied to the desktops",
            "Policy is blocking a tool the team needs",
        ],
        detail=[
            "The security team requires this by the end of the month.",
            "Change request is attached.",
            "This affects a whole team of users.",
            "We need confirmation once it is applied.",
            "The scan report is attached to the ticket.",
            "Please check for side effects first.",
        ],
        findings=[
            "Root cause: required policy setting was not part of the baseline.",
            "Root cause: policy object did not target the correct organisational unit.",
        ],
    ),
    Cause(
        id="RC12", name="Desktop no longer needed", share=0.05, inquiry_prob=0.70,
        severity="low", median_hours=22, reassign_mean=0.5, group="Desktop Support L1",
        services=(0.35, 0.25, 0.15, 0.0, 0.25), selfservice=True,
        kb_id="KB0112", kb_title="Decommission a desktop and cancel the subscription",
        actions={"VDI Deletion": 0.95, "Guidance Provided": 0.05},
        short=[
            "Delete unused {vm}, the user left the organisation",
            "Cancel the VM subscription",
            "Desktop is no longer required",
            "Please remove {vm} from our cost centre",
            "Decommission the desktop of a former contractor",
            "Release the licence for a departed colleague",
        ],
        detail=[
            "Their last working day was last month.",
            "We are trying to reduce cost this quarter.",
            "No data needs to be kept.",
            "The manager has confirmed this by email.",
            "Please confirm once it has been removed.",
            "This is one of several unused machines.",
        ],
        findings=[
            "Root cause: desktop was no longer needed after the owner left.",
            "Root cause: subscription was kept active after the project ended.",
        ],
    ),
    Cause(
        id="RC13", name="How-to question", share=0.05, inquiry_prob=0.95,
        severity="low", median_hours=6, reassign_mean=0.2, group="Desktop Support L1",
        services=(0.25, 0.3, 0.05, 0.3, 0.1), selfservice=True,
        kb_id="KB0113", kb_title="Using the virtual desktop: common how-to answers",
        actions={"Guidance Provided": 0.95, "Auto-resolved": 0.05},
        short=[
            "How do I use cloud storage in the desktop?",
            "Where do I find shared drives inside the session?",
            "How can I request a larger desktop?",
            "Question on how to print from the virtual desktop",
            "How do I save files so they persist?",
            "Where do I find the tool in the workspace?",
        ],
        detail=[
            "I am new to the virtual desktop.",
            "I could not find this in the intranet.",
            "A short explanation is enough.",
            "My colleague said you can help.",
            "Is there a guide for this?",
            "Not urgent.",
        ],
        findings=[
            "Root cause: user needed guidance; no platform fault.",
            "Root cause: documentation was hard to find.",
        ],
    ),
    Cause(
        id="RC14", name="Transient platform blip", share=0.06, inquiry_prob=0.10,
        severity="low", median_hours=2, reassign_mean=0.1, group="Desktop Support L1",
        services=(0.3, 0.2, 0.1, 0.2, 0.2), selfservice=False,
        kb_id="KB0114", kb_title="Brief slowness or disconnects: check monitoring before acting",
        actions={"Auto-resolved": 0.90, "VDI Restart": 0.10},
        short=[
            "Desktop slow for a few minutes then recovered",
            "Brief disconnect from {vm}, working now",
            "Monitoring alert: session latency spike",
            "Login failed once, worked on retry",
            "Intermittent lag reported, cannot reproduce",
            "Connection dropped briefly",
        ],
        detail=[
            "It lasted about five minutes.",
            "It is fine now but I wanted to report it.",
            "Several people mentioned the same thing in chat.",
            "No error message was shown.",
            "It has not happened again.",
            "Monitoring showed a short spike.",
        ],
        findings=[
            "Root cause: short-lived latency on the platform; no lasting fault found.",
            "Root cause: brief capacity peak on the host; recovered by itself.",
        ],
    ),
    Cause(
        id="RC15", name="Faulty patch regression", share=0.06, inquiry_prob=0.02,
        severity="high", median_hours=36, reassign_mean=2.2, group="Platform Engineering",
        services=(0.35, 0.2, 0.15, 0.1, 0.2), selfservice=False,
        kb_id="KB0115", kb_title="Problems after patching: identify and roll back the update",
        actions={"Patch Rollback": 0.60, "Server Restart": 0.25, "VDA Reinstallation": 0.15},
        short=[
            "{vm} not showing up after the update",
            "Desktop missing from the portal after patch night",
            "Application fails to start since the last update",
            "Blue screen after the Windows update on {vm}",
            "Login broken since the monthly patching",
            "Desktops will not boot after the update",
        ],
        detail=[
            "It started right after the maintenance window.",
            "Several colleagues report the same thing.",
            "Nothing else changed on our side.",
            "It was fine before the weekend.",
            "The desktop does not come back after a restart.",
            "This is the same as last month.",
        ],
        findings=[
            "Root cause: monthly update introduced a regression in the base image.",
            "Root cause: patch conflicted with the installed agent version.",
        ],
    ),
]

# Cause-neutral wording used for vague tickets (the hard cases).
VAGUE_SHORT = [
    "Cannot work, desktop issue",
    "Not working, please help",
    "Unable to connect",
    "Issue with my virtual desktop",
    "System problem since this morning",
    "Performance issue",
    "Need urgent help with my machine",
    "Something is wrong with my session",
]

PREFIXES = ["URGENT: ", "Please help - ", "Hi team, ", "Re: ", "[Escalation] ", "FYI: "]
SUFFIXES = [
    " Please advise.", " Blocking my work.", " Thanks!",
    " (raised on behalf of a colleague)", " - urgent",
]
