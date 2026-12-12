//! Item storage operations.

use lmadapt_types::{ArchivedItem, Item, ItemUpdate};
use rkyv::rancor;

use crate::{LmadaptDb, Result, StoreError};

impl LmadaptDb {
    /// Insert or update an item.
    ///
    /// Also updates secondary indices for skill and family lookups.
    pub fn insert_item(&self, item: &Item) -> Result<()> {
        item.validate().map_err(StoreError::Type)?;

        let bytes = item.to_bytes().map_err(StoreError::Type)?;
        let key = item.item_id.as_bytes();

        // Check if item already exists and remove old indices
        if let Some(old_bytes) = self.items.get(key)? {
            if let Ok(old_item) = rkyv::access::<ArchivedItem, rancor::Error>(&old_bytes) {
                self.remove_item_indices(old_item)?;
            }
        }

        // Insert item
        self.items.insert(key, bytes.as_slice())?;

        // Update skill index
        for skill in &item.skills {
            let index_key = format!("{}:{}", skill, item.item_id);
            self.items_by_skill.insert(index_key.as_bytes(), &[])?;
        }

        // Update family index
        if let Some(family_id) = &item.family_id {
            let index_key = format!("{}:{}", family_id, item.item_id);
            self.items_by_family.insert(index_key.as_bytes(), &[])?;
        }

        Ok(())
    }

    /// Get an item by ID.
    ///
    /// Returns the archived item for zero-copy access. To get an owned Item,
    /// use `get_item_owned`.
    pub fn get_item(&self, item_id: &str) -> Result<Option<sled::IVec>> {
        Ok(self.items.get(item_id.as_bytes())?)
    }

    /// Get an item by ID and deserialize to owned Item.
    pub fn get_item_owned(&self, item_id: &str) -> Result<Option<Item>> {
        match self.items.get(item_id.as_bytes())? {
            Some(bytes) => {
                let archived = rkyv::access::<ArchivedItem, rancor::Error>(&bytes)
                    .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                let item: Item = rkyv::deserialize::<Item, rancor::Error>(archived)
                    .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                Ok(Some(item))
            }
            None => Ok(None),
        }
    }

    /// Update an item with partial changes.
    ///
    /// Only the fields specified in the update will be changed.
    /// Returns the updated item if successful, or None if the item doesn't exist.
    ///
    /// # Arguments
    /// * `item_id` - The ID of the item to update
    /// * `update` - The partial update to apply
    /// * `updated_by` - Optional identifier of who is making the update
    ///
    /// # Example
    /// ```ignore
    /// let update = ItemUpdate::new()
    ///     .with_skills(vec!["math".to_string(), "algebra".to_string()])
    ///     .with_difficulty(0.5);
    /// let updated = db.update_item("item_001", &update, Some("admin"))?;
    /// ```
    pub fn update_item(
        &self,
        item_id: &str,
        update: &ItemUpdate,
        updated_by: Option<&str>,
    ) -> Result<Option<Item>> {
        // Validate the update first
        update.validate().map_err(StoreError::Type)?;

        // Get existing item
        let existing = match self.get_item_owned(item_id)? {
            Some(item) => item,
            None => return Ok(None),
        };

        // Apply update
        let updated = existing.apply_update(update, updated_by.map(|s| s.to_string()));

        // Validate the result
        updated.validate().map_err(StoreError::Type)?;

        // Store the updated item (this handles index updates)
        self.insert_item(&updated)?;

        Ok(Some(updated))
    }

    /// Delete an item by ID.
    pub fn delete_item(&self, item_id: &str) -> Result<bool> {
        let key = item_id.as_bytes();

        // Get old item to remove indices
        if let Some(old_bytes) = self.items.get(key)? {
            if let Ok(old_item) = rkyv::access::<ArchivedItem, rancor::Error>(&old_bytes) {
                self.remove_item_indices(old_item)?;
            }
            self.items.remove(key)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Get all item IDs for a skill.
    pub fn items_by_skill(&self, skill: &str) -> Result<Vec<String>> {
        let prefix = format!("{}:", skill);
        let mut item_ids = Vec::new();

        for result in self.items_by_skill.scan_prefix(prefix.as_bytes()) {
            let (key, _) = result?;
            // Key format is "skill:item_id"
            if let Some(item_id) = String::from_utf8_lossy(&key)
                .strip_prefix(&prefix)
                .map(|s| s.to_string())
            {
                item_ids.push(item_id);
            }
        }

        Ok(item_ids)
    }

    /// Get all item IDs for a family.
    pub fn items_by_family(&self, family_id: &str) -> Result<Vec<String>> {
        let prefix = format!("{}:", family_id);
        let mut item_ids = Vec::new();

        for result in self.items_by_family.scan_prefix(prefix.as_bytes()) {
            let (key, _) = result?;
            if let Some(item_id) = String::from_utf8_lossy(&key)
                .strip_prefix(&prefix)
                .map(|s| s.to_string())
            {
                item_ids.push(item_id);
            }
        }

        Ok(item_ids)
    }

    /// Get all active item IDs.
    pub fn active_items(&self) -> Result<Vec<String>> {
        let mut item_ids = Vec::new();

        for result in self.items.iter() {
            let (key, value) = result?;
            if let Ok(item) = rkyv::access::<ArchivedItem, rancor::Error>(&value) {
                if item.active {
                    item_ids.push(String::from_utf8_lossy(&key).to_string());
                }
            }
        }

        Ok(item_ids)
    }

    /// Count items.
    pub fn count_items(&self) -> usize {
        self.items.len()
    }

    /// Get all item IDs.
    pub fn all_item_ids(&self) -> Result<Vec<String>> {
        let mut item_ids = Vec::new();
        for result in self.items.iter() {
            let (key, _) = result?;
            item_ids.push(String::from_utf8_lossy(&key).to_string());
        }
        Ok(item_ids)
    }

    /// Iterate over all items.
    pub fn iter_items(&self) -> impl Iterator<Item = Result<(String, sled::IVec)>> + '_ {
        self.items.iter().map(|result| {
            let (key, value) = result?;
            let id = String::from_utf8_lossy(&key).to_string();
            Ok((id, value))
        })
    }

    /// Remove indices for an item.
    fn remove_item_indices(&self, item: &ArchivedItem) -> Result<()> {
        let item_id: &str = item.item_id.as_str();

        for skill in item.skills.iter() {
            let skill_str: &str = skill.as_str();
            let index_key = format!("{}:{}", skill_str, item_id);
            self.items_by_skill.remove(index_key.as_bytes())?;
        }

        if let Some(family_id) = item.family_id.as_ref() {
            let family_str: &str = family_id.as_str();
            let index_key = format!("{}:{}", family_str, item_id);
            self.items_by_family.remove(index_key.as_bytes())?;
        }

        Ok(())
    }

    /// Batch insert items.
    pub fn insert_items(&self, items: &[Item]) -> Result<usize> {
        let mut count = 0;
        for item in items {
            self.insert_item(item)?;
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmadapt_types::{EvalType, ItemFormat};

    fn create_test_item(id: &str, skills: Vec<&str>) -> Item {
        let mut item = Item::new(
            id.to_string(),
            format!("Question for {}", id),
            skills.into_iter().map(|s| s.to_string()).collect(),
        );
        item.format = ItemFormat::ShortAnswer;
        item.eval_type = EvalType::ExactMatch;
        item
    }

    #[test]
    fn test_insert_and_get_item() {
        let db = LmadaptDb::open_temp().unwrap();
        let item = create_test_item("item_001", vec!["math", "algebra"]);

        db.insert_item(&item).unwrap();

        let retrieved = db.get_item_owned("item_001").unwrap().unwrap();
        assert_eq!(retrieved.item_id, "item_001");
        assert_eq!(retrieved.skills, vec!["math", "algebra"]);
    }

    #[test]
    fn test_items_by_skill() {
        let db = LmadaptDb::open_temp().unwrap();

        db.insert_item(&create_test_item("item_001", vec!["math"]))
            .unwrap();
        db.insert_item(&create_test_item("item_002", vec!["math", "calculus"]))
            .unwrap();
        db.insert_item(&create_test_item("item_003", vec!["physics"]))
            .unwrap();

        let math_items = db.items_by_skill("math").unwrap();
        assert_eq!(math_items.len(), 2);
        assert!(math_items.contains(&"item_001".to_string()));
        assert!(math_items.contains(&"item_002".to_string()));

        let physics_items = db.items_by_skill("physics").unwrap();
        assert_eq!(physics_items.len(), 1);
    }

    #[test]
    fn test_items_by_family() {
        let db = LmadaptDb::open_temp().unwrap();

        let mut item1 = create_test_item("item_001", vec!["math"]);
        item1.family_id = Some("family_A".to_string());
        let mut item2 = create_test_item("item_002", vec!["math"]);
        item2.family_id = Some("family_A".to_string());
        let item3 = create_test_item("item_003", vec!["math"]);

        db.insert_item(&item1).unwrap();
        db.insert_item(&item2).unwrap();
        db.insert_item(&item3).unwrap();

        let family_items = db.items_by_family("family_A").unwrap();
        assert_eq!(family_items.len(), 2);
    }

    #[test]
    fn test_delete_item() {
        let db = LmadaptDb::open_temp().unwrap();
        let item = create_test_item("item_001", vec!["math"]);

        db.insert_item(&item).unwrap();
        assert!(db.get_item("item_001").unwrap().is_some());

        db.delete_item("item_001").unwrap();
        assert!(db.get_item("item_001").unwrap().is_none());

        // Index should also be removed
        let math_items = db.items_by_skill("math").unwrap();
        assert!(math_items.is_empty());
    }

    #[test]
    fn test_update_item() {
        let db = LmadaptDb::open_temp().unwrap();

        let mut item = create_test_item("item_001", vec!["math"]);
        db.insert_item(&item).unwrap();

        // Update skills
        item.skills = vec!["physics".to_string()];
        db.insert_item(&item).unwrap();

        // Old skill index should be removed
        let math_items = db.items_by_skill("math").unwrap();
        assert!(math_items.is_empty());

        // New skill index should exist
        let physics_items = db.items_by_skill("physics").unwrap();
        assert_eq!(physics_items.len(), 1);
    }

    #[test]
    fn test_active_items() {
        let db = LmadaptDb::open_temp().unwrap();

        let item1 = create_test_item("item_001", vec!["math"]);
        let mut item2 = create_test_item("item_002", vec!["math"]);
        item2.active = false;

        db.insert_item(&item1).unwrap();
        db.insert_item(&item2).unwrap();

        let active = db.active_items().unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0], "item_001");
    }

    #[test]
    fn test_update_item_with_item_update() {
        let db = LmadaptDb::open_temp().unwrap();

        let item = create_test_item("item_001", vec!["math"]);
        db.insert_item(&item).unwrap();

        // Create an update using ItemUpdate
        let update = ItemUpdate::new()
            .with_skills(vec!["physics".to_string(), "mechanics".to_string()])
            .with_difficulty(0.7)
            .with_source("dataset:physics101".to_string());

        let updated = db
            .update_item("item_001", &update, Some("editor@example.com"))
            .unwrap()
            .unwrap();

        // Verify fields updated
        assert_eq!(updated.skills, vec!["physics", "mechanics"]);
        assert_eq!(updated.difficulty, 0.7);
        assert_eq!(updated.source, Some("dataset:physics101".to_string()));
        assert_eq!(updated.updated_by, Some("editor@example.com".to_string()));
        assert!(updated.updated_at.is_some());
        assert_eq!(updated.version, "1.1");

        // Verify indices updated
        let math_items = db.items_by_skill("math").unwrap();
        assert!(math_items.is_empty());

        let physics_items = db.items_by_skill("physics").unwrap();
        assert_eq!(physics_items.len(), 1);
    }

    #[test]
    fn test_update_nonexistent_item() {
        let db = LmadaptDb::open_temp().unwrap();

        let update = ItemUpdate::new().with_difficulty(0.5);
        let result = db.update_item("nonexistent", &update, None).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_update_item_invalid_update() {
        let db = LmadaptDb::open_temp().unwrap();

        let item = create_test_item("item_001", vec!["math"]);
        db.insert_item(&item).unwrap();

        // Invalid update (empty skills)
        let update = ItemUpdate::new().with_skills(vec![]);
        let result = db.update_item("item_001", &update, None);
        assert!(result.is_err());
    }
}
