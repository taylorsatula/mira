"""
Contacts CRUD over the per-user SQLite `contacts` table.

Every column holding user text is declared `encrypted__`-prefixed, so the store
decrypts on read and encrypts on write. That is why the tool never queries the
name column in SQL: duplicate detection and name lookup load the rows and
compare the decrypted values in Python, and output dicts keep the
`encrypted__` storage keys for the API boundary to project.

An identifier-addressed lookup resolves UUID first, then exact name, then name
prefix, then substring, and the outcome decides the shape of the reply. A
unique match acts. Several matches return a `success: False` dict carrying
`ambiguous` — or `needs_confirmation` with the candidate, for a partial-name
match on delete or update — so the model can re-ask with a UUID. No match at
all raises `ContactNotFoundError`, a ValueError subclass, because a returned
`success: False` flag lets a caller report success on an absent resource; the
API maps that raise onto its 404 envelope.
"""

import inspect
import json
import logging
import uuid
from typing import Dict, Any, Optional

from pydantic import BaseModel, Field

from utils.timezone_utils import utc_now, format_utc_iso

from tools.repo import Tool
from tools.registry import registry



class ContactsToolConfig(BaseModel):
    """
    Configuration for the contacts_tool.

    Defines the parameters that control the contacts tool's behavior.
    """
    enabled: bool = Field(
        default=True,
        description="Whether this tool is enabled by default"
    )

registry.register("contacts_tool", ContactsToolConfig)


class ContactNotFoundError(ValueError):
    """Raised when an identifier-addressed contacts operation finds no match.

    A ValueError subclass so the documented tool contract ("Raises:
    ValueError") holds for every caller that catches ValueError, while the
    actions handler can distinguish not-found from other validation failures
    and map it to the 404 missing-id envelope. Not-found is a raise, never a
    returned `success: False` flag — a returned flag lets callers report
    success on absent resources. Ambiguous matches and partial-match
    confirmations are NOT not-found: they remain returned soft-path dicts the
    handler surfaces truthfully.
    """



class ContactsTool(Tool):
    """
    Simple contacts management tool.
    
    This tool provides basic contact management functionality including
    adding, retrieving, listing, and deleting contacts.
    """

    name = "contacts_tool"
    
    simple_description = "Store and retrieve contact information (name, email, phone, address, pager address). Search by name or view all contacts. Link reminders to a specific person's UUID."
    tool_schema = {
        "name": "contacts_tool",
        "description": "Manages personal contacts with basic CRUD operations. Each contact has a unique UUID for linking to other tools.",
        "input_schema": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["add_contact", "get_contact", "list_contacts", "delete_contact", "update_contact"],
                        "description": "The operation to perform"
                    },
                    "name": {
                        "type": "string",
                        "description": "Contact's full name (required for add_contact, optional for update_contact)"
                    },
                    "email": {
                        "type": "string",
                        "description": "Contact's email address (optional)"
                    },
                    "phone": {
                        "type": "string",
                        "description": "Contact's phone number (optional)"
                    },
                    "street": {
                        "type": "string",
                        "description": "Street address (optional for add_contact and update_contact)"
                    },
                    "city": {
                        "type": "string",
                        "description": "City (optional for add_contact and update_contact)"
                    },
                    "state": {
                        "type": "string",
                        "description": "State (optional for add_contact and update_contact)"
                    },
                    "zip": {
                        "type": "string",
                        "description": "ZIP code (optional for add_contact and update_contact)"
                    },
                    "pager_address": {
                        "type": "string",
                        "description": "Contact's pager address, e.g. username or user@domain (optional for add_contact and update_contact)"
                    },
                    "identifier": {
                        "type": "string",
                        "description": "Contact UUID or name to search for/update/delete (required for get_contact, delete_contact, update_contact)"
                    },
                    "contacts": {
                        "type": "string",
                        "description": "JSON array of contacts for batch add_contact operations. Each contact should have name, email, phone, street, city, state, zip, pager_address fields. Use this instead of individual fields for bulk imports."
                    }
                },
                "required": ["operation"],
                "additionalProperties": True
            }
        }

    def __init__(self):
        """Initialize the contacts tool."""
        super().__init__()
        self.logger = logging.getLogger(__name__)

    def _format_contact(self, contact: Dict[str, Any]) -> Dict[str, Any]:
        """Format a contact using the encrypted field contract."""
        formatted = {
            "uuid": contact["id"],
            "encrypted__name": contact.get("encrypted__name"),
            "encrypted__email": contact.get("encrypted__email"),
            "encrypted__phone": contact.get("encrypted__phone"),
            "encrypted__street": contact.get("encrypted__street"),
            "encrypted__city": contact.get("encrypted__city"),
            "encrypted__state": contact.get("encrypted__state"),
            "encrypted__zip": contact.get("encrypted__zip"),
            "encrypted__pager_address": contact.get("encrypted__pager_address"),
        }
        if "created_at" in contact:
            formatted["created_at"] = contact["created_at"]
        if "updated_at" in contact:
            formatted["updated_at"] = contact["updated_at"]
        return formatted

    def _find_by_identifier(self, identifier: str) -> Dict[str, Any]:
        """Helper to resolve an identifier to a specific contact or candidates.

        Returns a dict with one of:
        - {"contact": {...}, "matched_by": "id|name|partial"}
        - {"ambiguous": True, "matches": [..]}
        - {}
        """
        if not identifier:
            return {}
        ident = identifier.strip()

        contacts = self.db.select('contacts', 'id = :identifier', {'identifier': ident})
        if contacts:
            return {"contact": contacts[0], "matched_by": "id"}

        all_contacts = self.db.select('contacts')
        ident_lower = ident.lower()
        exact = [c for c in all_contacts if (c.get('encrypted__name') or '').strip().lower() == ident_lower]
        if exact:
            return {"contact": exact[0], "matched_by": "name"}

        starts = [c for c in all_contacts if (c.get('encrypted__name') or '').strip().lower().startswith(ident_lower)]

        if starts:
            if len(starts) == 1:
                return {"contact": starts[0], "matched_by": "partial"}
            formatted = [self._format_contact(c) for c in starts[:10]]
            return {"ambiguous": True, "matches": formatted}

        contains = [c for c in all_contacts if ident_lower in (c.get('encrypted__name') or '').strip().lower()]

        if len(contains) == 1:
            return {"contact": contains[0], "matched_by": "partial"}
        if len(contains) > 1:
            formatted = [self._format_contact(c) for c in contains[:10]]
            return {"ambiguous": True, "matches": formatted}

        return {}
    
    def run(self, operation: str, **kwargs) -> Dict[str, Any]:
        """
        Execute a contacts tool operation.
        
        Args:
            operation: The operation to perform
            **kwargs: Operation-specific parameters
            
        Returns:
            Dict containing the operation results
            
        Raises:
            ValueError: If operation fails or parameters are invalid
        """
        try:
            if operation == "add_contact" and "contacts" in kwargs:
                return self._batch_add_contacts(kwargs.get("contacts"))

            # The schema is shared across operations (additionalProperties: true), so a
            # parameter meant for one operation is dropped before calling another.
            operation_map = {
                "add_contact": self._add_contact,
                "get_contact": self._get_contact,
                "list_contacts": self._list_contacts,
                "delete_contact": self._delete_contact,
                "update_contact": self._update_contact,
            }
            method = operation_map.get(operation)
            if method is None:
                self.logger.error(f"Unknown operation '{operation}' in contacts_tool")
                raise ValueError(
                    f"Unknown operation: {operation}. Valid operations are: "
                    "add_contact, get_contact, list_contacts, delete_contact, update_contact"
                )
            accepted = set(inspect.signature(method).parameters)
            filtered = {k: v for k, v in kwargs.items() if k in accepted}
            return method(**filtered)
        except Exception as e:
            self.logger.error(f"Error executing contacts_tool operation '{operation}': {e}")
            raise
    
    def _add_contact(self, name: str, email: Optional[str] = None, phone: Optional[str] = None,
                    street: Optional[str] = None, city: Optional[str] = None,
                    state: Optional[str] = None, zip: Optional[str] = None,
                    pager_address: Optional[str] = None) -> Dict[str, Any]:
        """
        Add a new contact.

        Args:
            name: Contact's full name
            email: Contact's email address
            phone: Contact's phone number
            street: Street address
            city: City
            state: State
            zip: ZIP code
            pager_address: Contact's pager address (username or user@domain)

        Returns:
            Dict containing the operation result
        """
        if not name or not isinstance(name, str):
            self.logger.error(f"Invalid contact name provided: {repr(name)}")
            raise ValueError("Contact name is required and must be a non-empty string")

        # Check duplicates by loading and comparing decrypted names (name is encrypted at rest)
        existing = self.db.select('contacts')
        name_lower = name.strip().lower()
        for contact in existing:
            if (contact.get('encrypted__name') or '').strip().lower() == name_lower:
                self.logger.info(f"Contact '{name}' already exists, returning existing contact")
                return {
                    "success": True,
                    "duplicate": True,
                    "contact": self._format_contact(contact),
                    "message": f"Contact '{name}' already exists (returning existing contact)"
                }
        
        contact_id = str(uuid.uuid4())
        timestamp = format_utc_iso(utc_now())
        
        contact_data = {
            'id': contact_id,
            'encrypted__name': name,
            'encrypted__email': email,
            'encrypted__phone': phone,
            'encrypted__street': street,
            'encrypted__city': city,
            'encrypted__state': state,
            'encrypted__zip': zip,
            'encrypted__pager_address': pager_address,
            'created_at': timestamp,
            'updated_at': timestamp
        }
        
        self.db.insert('contacts', contact_data)
        
        return {
            "success": True,
            "contact": self._format_contact(contact_data),
            "message": f"Added contact {name}"
        }

    def _batch_add_contacts(self, contacts_json: str) -> Dict[str, Any]:
        """
        Add multiple contacts from JSON array.

        Args:
            contacts_json: JSON string containing array of contact objects

        Returns:
            Dict containing batch operation results
        """
        try:
            contacts = json.loads(contacts_json)
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON in contacts array: {e}")
            raise ValueError(f"Invalid JSON in contacts array: {e}")

        if not isinstance(contacts, list):
            raise ValueError("contacts must be a JSON array")

        results = []
        added = 0
        duplicates = 0
        errors = []

        for contact in contacts:
            try:
                result = self._add_contact(
                    name=contact.get('name'),
                    email=contact.get('email'),
                    phone=contact.get('phone'),
                    street=contact.get('street'),
                    city=contact.get('city'),
                    state=contact.get('state'),
                    zip=contact.get('zip'),
                    pager_address=contact.get('pager_address')
                )
                if result.get('duplicate'):
                    duplicates += 1
                else:
                    added += 1
                results.append(result)
            except Exception as e:
                errors.append(f"{contact.get('name', 'unknown')}: {str(e)}")

        return {
            "success": True,
            "added": added,
            "duplicates": duplicates,
            "errors": errors,
            "total": len(contacts),
            "message": f"Batch add complete: {added} added, {duplicates} duplicates, {len(errors)} errors"
        }

    def _get_contact(self, identifier: str) -> Dict[str, Any]:
        """
        Get contact details by UUID or name.

        Args:
            identifier: Contact UUID or name to search for

        Returns:
            Dict containing the contact information

        Raises:
            ContactNotFoundError (a ValueError): if no contact matches
        """
        if not identifier or not identifier.strip():
            self.logger.error("Missing contact identifier in get_contact operation")
            raise ValueError("Contact identifier is required")
        
        resolved = self._find_by_identifier(identifier)
        if not resolved:
            self.logger.error(f"Contact '{identifier}' not found in get_contact operation")
            raise ContactNotFoundError(
                f"No contact matches '{identifier}'. Try a fuller name or a UUID."
            )

        if resolved.get('ambiguous'):
            return {
                "success": False,
                "ambiguous": True,
                "matches": resolved['matches'],
                "message": f"Multiple contacts match '{identifier}'. Please specify one by UUID or full name."
            }

        contact = resolved['contact']
        return {
            "success": True,
            "contact": self._format_contact(contact),
            "matched_by": resolved.get('matched_by'),
            "message": f"Found contact {contact['encrypted__name']} (matched by {resolved.get('matched_by')})"
        }
    
    def _list_contacts(self) -> Dict[str, Any]:
        """
        List all contacts.
        
        Returns:
            Dict containing all contacts
        """
        contacts = self.db.select('contacts')
        
        formatted_contacts = []
        for contact in contacts:
            formatted_contacts.append(self._format_contact(contact))
        
        return {
            "success": True,
            "contacts": formatted_contacts,
            "message": f"Found {len(formatted_contacts)} contact(s)"
        }
    
    def _delete_contact(self, identifier: str) -> Dict[str, Any]:
        """
        Delete a contact by UUID or name.

        Args:
            identifier: Contact UUID or name to delete

        Returns:
            Dict containing the operation result (or a soft-path dict for
            ambiguous matches / partial-match confirmations)

        Raises:
            ContactNotFoundError (a ValueError): if no contact matches
        """
        if not identifier:
            self.logger.error("Missing contact identifier in delete_contact operation")
            raise ValueError("Contact identifier is required")
        
        resolved = self._find_by_identifier(identifier)

        if not resolved:
            self.logger.error(f"Contact '{identifier}' not found in delete_contact operation")
            raise ContactNotFoundError(f"Contact '{identifier}' not found")

        if resolved.get('ambiguous'):
            return {
                "success": False,
                "ambiguous": True,
                "matches": resolved['matches'],
                "message": f"Multiple contacts match '{identifier}'. Please re-run with a UUID to confirm deletion."
            }

        if resolved.get('matched_by') == 'partial':
            c = resolved['contact']
            return {
                "success": False,
                "needs_confirmation": True,
                "candidate": self._format_contact(c),
                "message": f"Delete candidate matched by partial name. Re-run with UUID {c['id']} to confirm."
            }
        contact = resolved['contact']

        rows_deleted = self.db.delete(
            'contacts',
            'id = :id',
            {'id': contact['id']}
        )
        if rows_deleted == 0:
            raise ContactNotFoundError(f"Contact not found or already deleted: {contact['id']}")

        return {
            "success": True,
            "deleted_contact": self._format_contact(contact),
            "message": f"Deleted contact {contact['encrypted__name']}"
        }
    
    def _update_contact(self, identifier: str, name: Optional[str] = None,
                       email: Optional[str] = None, phone: Optional[str] = None,
                       street: Optional[str] = None, city: Optional[str] = None,
                       state: Optional[str] = None, zip: Optional[str] = None,
                       pager_address: Optional[str] = None) -> Dict[str, Any]:
        """
        Update an existing contact.

        Args:
            identifier: Contact UUID or name to update
            name: New name
            email: New email
            phone: New phone
            street: New street address
            city: New city
            state: New state
            zip: New ZIP code
            pager_address: New pager address

        Returns:
            Dict containing the operation result (or a soft-path dict for
            ambiguous matches / partial-match confirmations)

        Raises:
            ContactNotFoundError (a ValueError): if no contact matches
            ValueError: if no update fields are provided or the new name is a duplicate
        """
        if not identifier:
            self.logger.error("Missing contact identifier in update_contact operation")
            raise ValueError("Contact identifier is required")
        
        resolved = self._find_by_identifier(identifier)
        if not resolved:
            self.logger.error(f"Contact '{identifier}' not found in update_contact operation")
            raise ContactNotFoundError(f"Contact '{identifier}' not found")

        if resolved.get('ambiguous'):
            return {
                "success": False,
                "ambiguous": True,
                "matches": resolved['matches'],
                "message": f"Multiple contacts match '{identifier}'. Please re-run with a UUID to specify which to update."
            }

        if resolved.get('matched_by') == 'partial':
            c = resolved['contact']
            return {
                "success": False,
                "needs_confirmation": True,
                "candidate": self._format_contact(c),
                "message": f"Update candidate matched by partial name. Re-run with UUID {c['id']} to confirm."
            }
        contact = resolved['contact']

        if all(
            value is None
            for value in (name, email, phone, street, city, state, zip, pager_address)
        ):
            self.logger.error("No update fields provided in update_contact operation")
            raise ValueError(
                "At least one of name, email, phone, street, city, state, zip, "
                "or pager_address must be provided to update"
            )

        if name is not None:
            all_contacts = self.db.select('contacts')
            name_lower = name.strip().lower()
            dupes = [c for c in all_contacts if c['id'] != contact['id'] and (c.get('encrypted__name') or '').strip().lower() == name_lower]
            if dupes:
                self.logger.error(f"Duplicate contact name '{name}' in update_contact operation")
                raise ValueError(f"Contact with name '{name}' already exists")

        update_data = {'updated_at': format_utc_iso(utc_now())}
        if name is not None:
            update_data['encrypted__name'] = name
        if email is not None:
            update_data['encrypted__email'] = email
        if phone is not None:
            update_data['encrypted__phone'] = phone
        if street is not None:
            update_data['encrypted__street'] = street
        if city is not None:
            update_data['encrypted__city'] = city
        if state is not None:
            update_data['encrypted__state'] = state
        if zip is not None:
            update_data['encrypted__zip'] = zip
        if pager_address is not None:
            update_data['encrypted__pager_address'] = pager_address
        
        rows_updated = self.db.update(
            'contacts',
            update_data,
            'id = :id',
            {'id': contact['id']}
        )
        if rows_updated == 0:
            raise ContactNotFoundError(f"Contact not found: {contact['id']}")
        
        updated_contacts = self.db.select(
            'contacts',
            'id = :id',
            {'id': contact['id']}
        )
        
        if updated_contacts:
            updated_contact = updated_contacts[0]
            return {
                "success": True,
                "contact": self._format_contact(updated_contact),
                "message": f"Updated contact {updated_contact['encrypted__name']}"
            }
        
        raise ValueError("Failed to retrieve updated contact")
    
