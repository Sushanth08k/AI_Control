# Annotated examples

These are provisional expected answers for five development files. [Machine-readable annotations](manifest.json) ? [Scoring notes](README.md) ? [Measured results](../../../docs/extraction_baseline.md)

## orion

[View source](../../../tests/fixtures/orion.txt)

### O1 ? customer transaction histories

| Field | Expected answer |
|---|---|
| actor | financial institutions |
| modality | must |
| action_lemma | maintain |
| object | customer transaction histories |
| normalized_retention_period | 7 years |

Required source phrases

- customer transaction histories


### O2 ? secondary compliance archive repository

| Field | Expected answer |
|---|---|
| actor | No actor stated |
| modality | must |
| action_lemma | transfer |
| object | Financial transaction records |
| condition | whose transaction_date is older than 7 years |
| exception | Any transaction associated with an open compliance inquiry or flagged with an active investigation status (investigation_status = 'ACTIVE') |

Required source phrases

- secondary compliance archive repository
- is strictly exempt from archival and source deletion


### O3 ? preserved indefinitely

| Field | Expected answer |
|---|---|
| actor | No actor stated |
| modality | must |
| action_lemma | preserve |
| object | Any account or record |
| condition | marked under legal hold (legal_hold = 1) |
| retention_period | indefinitely until investigation resolution |

Required source phrases

- preserved indefinitely


### O4 ? Source records

| Field | Expected answer |
|---|---|
| actor | No actor stated |
| modality | may |
| action_lemma | delete |
| object | Source records |
| condition | following 100% cryptographic reconciliation and dual-officer electronic signoff |

Required source phrases

- Source records
- is strictly exempt from archival and source deletion


## settlements

[View source](settlements.txt)

### S1 ? unmatched payments

| Field | Expected answer |
|---|---|
| actor | Settlement officers |
| modality | must |
| action_lemma | review |
| object | unmatched payments |
| normalized_frequency | weekly |

Required source phrases

- unmatched payments
- These reviews must occur every week
- shall review unmatched payments weekly


### S2 ? notify Finance

| Field | Expected answer |
|---|---|
| actor | Treasury Manager |
| modality | must |
| action_lemma | notify |
| object | Finance |
| condition | If a payment remains unmatched |
| normalized_deadline | within 2 business days |

Required source phrases

- notify Finance


### S3 ? notification receipts

| Field | Expected answer |
|---|---|
| actor | Treasury Manager |
| modality | must |
| action_lemma | retain |
| object | notification receipts |
| normalized_retention_period | 3 years |

Required source phrases

- notification receipts


## equipment

[View source](equipment.md)

### E1 ? Cooling system inspection

| Field | Expected answer |
|---|---|
| actor | No actor stated |
| modality | must |
| action_lemma | perform |
| object | Cooling system inspection |
| normalized_frequency | monthly |
| condition | Every 10 calendar days for outdoor units |

Required source phrases

- Cooling system inspection
- The following inspection activities and minimum frequencies apply

- frequency comes from row 1, Minimum frequency
- condition comes from row 1, Additional condition

### E2 ? Compressor check

| Field | Expected answer |
|---|---|
| actor | No actor stated |
| modality | must |
| action_lemma | perform |
| object | Compressor check |
| normalized_frequency | quarterly |
| condition | Every month for leased equipment |

Required source phrases

- Compressor check
- The following inspection activities and minimum frequencies apply

- frequency comes from row 2, Minimum frequency
- condition comes from row 2, Additional condition

### E3 ? Battery test

| Field | Expected answer |
|---|---|
| actor | No actor stated |
| modality | must |
| action_lemma | perform |
| object | Battery test |
| normalized_frequency | annually |
| condition | Before commissioning for replacement batteries |

Required source phrases

- Battery test
- The following inspection activities and minimum frequencies apply

- frequency comes from row 3, Minimum frequency
- condition comes from row 3, Additional condition

## shipping

[View source](shipping.txt)

### D1 ? Dispatch manifests

| Field | Expected answer |
|---|---|
| actor | Warehouse Manager |
| modality | must |
| action_lemma | approve |
| object | Dispatch manifests |
| dependency | before shipment |

Required source phrases

- Dispatch manifests


### D2 ? delivery codes

| Field | Expected answer |
|---|---|
| actor | Drivers |
| modality | must_not |
| action_lemma | share |
| object | delivery codes |

Required source phrases

- delivery codes


### D3 ? Drivers must report

| Field | Expected answer |
|---|---|
| actor | Drivers |
| modality | must |
| action_lemma | report |
| object | damaged parcels |
| normalized_deadline | within 2 calendar days |

Required source phrases

- Drivers must report


### D4 ? Supervisors must report

| Field | Expected answer |
|---|---|
| actor | Supervisors |
| modality | must |
| action_lemma | report |
| object | damaged parcels |
| normalized_deadline | within 2 business days |

Required source phrases

- Supervisors must report


### D5 ? dispatch exceptions

| Field | Expected answer |
|---|---|
| actor | Inspectors |
| modality | should |
| action_lemma | review |
| object | dispatch exceptions |
| normalized_frequency | monthly |

Required source phrases

- dispatch exceptions


## observations

[View source](observations.md)

No obligations expected. These are observations of completed batches.
