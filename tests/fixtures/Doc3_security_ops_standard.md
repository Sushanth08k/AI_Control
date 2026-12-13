INFORMATION SECURITY OPERATIONS STANDARD
Document ID: ISO-STD-014 | Version 3.2 | Effective 1 March 2026

1. Purpose and Scope
1.1 This standard defines the minimum security operations controls for all production systems.
1.2 The CISO is the owner of this standard.

2. Definitions
2.1 "Critical systems" means systems classified as Tier 1 in the Asset Register.
2.2 "Privileged accounts" means accounts with administrative rights.

3. Access Management
3.1 Privileged accounts must be reviewed by the IT Security Team on a quarterly basis.
3.2 The outcome of each review must be documented and retained as per Section 8.
3.3 Access for leavers must be revoked within 24 hours of the termination date, unless the account is subject to legal hold.
3.4 Shared accounts are prohibited except for break-glass accounts.
3.5 Emergency access requests shall be approved by the CISO prior to access being granted. Approvals must be recorded in the ticketing system.

4. Patch Management
4.1 Security patches must be applied to production systems within the timelines in Table 1.

Table 1: Patch deployment timelines
| Severity | Critical systems | Other systems |
| --- | --- | --- |
| Critical | 7 days | 14 days |
| High | 14 days | 30 days |
| Medium | 30 days | 60 days |

4.2 The System Owner may request an exception to Table 1. Exceptions must be approved by the Risk Committee and reviewed every six months.

5. Logging and Monitoring
5.1 Audit logs for critical systems must be centrally collected.
5.2 The SOC Team must review alerts daily. Alerts classified as High must be escalated to the Incident Manager within 1 hour.
5.3 Log integrity shall be verified weekly.

6. Backup
Table 2: Backup requirements
| System tier | Backup frequency | Responsible | Restore test |
| --- | --- | --- | --- |
| Tier 1 | Daily | DBA Team | Quarterly |
| Tier 2 | Weekly | DBA Team | Annually |

7. Exceptions
7.1 The requirements in Sections 3 and 5 do not apply to systems that have been decommissioned and are pending disposal.

8. Retention
8.1 Records produced under this standard must be retained for 7 years from the date of creation.
8.2 Access review records and exception approvals must be retained for 10 years.
